// Flash-style canonical GGUF parity tests: 4-D trailing-singleton experts [L, F, E, 1], Q8_0 dense weights
// (Q8_0 fusion + I8H expansion plan), router_bias_space="logit", ssm.decay_min=-20.0, and post-attention MTP
// (blk.<N> without ffn_pre_exp_norm.weight).
#include "nemochonk_test_util.hpp"

#include "gguf.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"
#include "nemochonk_plan.hpp"

#ifdef NEMOCHONK_TEST_CUDA
#include "device_caps.hpp"
#include "engine.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "tqllm/model.hpp"
#include <cuda_runtime.h>
#endif

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace nemochonk_test {

void run_nemochonk_flash_ref_tests(const std::filesystem::path & dir, const std::vector<int32_t> & ids) {
    using namespace tqllm;
    Rng frng;
    frng.state = 0x517cc1b727220a95ull;
    GgufWriter gf;
    const int D = TinyDims::hidden, V = TinyDims::vocab, S = TinyDims::hc_mult;
    const int nh = TinyDims::n_head, hd = TinyDims::head_dim, ih = TinyDims::idx_n_head, id = TinyDims::idx_head_dim;
    const int gh = TinyDims::gdp_h, gdk = TinyDims::gdp_dk, gdv = TinyDims::gdp_dv, gr = TinyDims::gdp_r, ck = TinyDims::gdp_conv_k;
    const int E = TinyDims::n_expert, L = TinyDims::latent, Fe = TinyDims::ff_exp, Fd = 256;  // Fd=256 >= dsa_fused rows (210) so Q8_0 dsa_fused fuses too!

    gf.kv_str("general.architecture", "nemochonk");
    gf.kv_u32("nemochonk.block_count", 5);  // 4 trunk + 1 nextn MTP at blk.4
    gf.kv_u32("nemochonk.nextn_predict_layers", 1);
    gf.kv_u32("nemochonk.context_length", 128);
    gf.kv_u32("nemochonk.embedding_length", D);
    gf.kv_u32("nemochonk.vocab_size", V);
    gf.kv_u32("nemochonk.attention.head_count", nh);
    gf.kv_u32_arr("nemochonk.attention.head_count_kv", {0, 0, 1, 0, 1});
    gf.kv_u32("nemochonk.attention.key_length", hd);
    gf.kv_u32("nemochonk.attention.value_length", hd);
    gf.kv_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    gf.kv_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
    gf.kv_u32("nemochonk.attention.indexer.head_count", ih);
    gf.kv_u32("nemochonk.attention.indexer.key_length", id);
    gf.kv_u32("nemochonk.attention.indexer.top_k", TinyDims::idx_top_k);
    gf.kv_u32("nemochonk.ssm.conv_kernel", ck);
    gf.kv_u32("nemochonk.ssm.group_count", gh);
    gf.kv_u32("nemochonk.ssm.state_size", gdk);
    gf.kv_u32("nemochonk.ssm.inner_size", gh * gdv);
    gf.kv_f32("nemochonk.ssm.decay_min", -20.0f);
    gf.kv_u32("nemochonk.hyper_connection.count", S);
    gf.kv_u32("nemochonk.expert_count", E);
    gf.kv_u32("nemochonk.expert_used_count", TinyDims::n_expert_used);
    gf.kv_u32("nemochonk.expert_shared_count", 1);
    gf.kv_u32("nemochonk.moe_latent_size", L);
    gf.kv_f32("nemochonk.expert_weights_scale", TinyDims::routed_scale);
    gf.kv_u32("nemochonk.expert_weights_norm", 1);
    gf.kv_str("nemochonk.router_bias_space", "logit");
    gf.kv_f32("nemochonk.squared_relu_tanh_clamp_scale", TinyDims::relu_clamp);
    gf.kv_u32_arr("nemochonk.feed_forward_length", {uint32_t(Fd), 0, 0, 0, 0});
    gf.kv_u32_arr("nemochonk.expert_feed_forward_length", {0, 0, uint32_t(Fe), 0, uint32_t(Fe)});
    gf.kv_u32("tokenizer.ggml.eos_token_id", 2);
    {
        std::vector<std::string> toks(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) toks[static_cast<size_t>(i)] = "t" + std::to_string(i);
        toks[3] = "[INST]";
        toks[4] = "[/INST]";
        gf.kv_str_arr("tokenizer.ggml.tokens", toks);
    }

    auto add_q8 = [&](const std::string & name, int rows, int cols, float scale = 0.15f) {
        const auto w = frng.vec(size_t(rows) * size_t(cols), scale);
        gf.add_tensor(name, GGML_Q8_0, {uint64_t(cols), uint64_t(rows), 1, 1}, to_q8_0_bytes(w, rows, cols));
    };
    auto add_f32v = [&](const std::string & name, int n, float bias = 0.0f, float scale = 0.05f) {
        auto v = frng.vec(size_t(n), scale);
        for (float & x : v) x += bias;
        gf.add_tensor(name, GGML_F32, {uint64_t(n), 1, 1, 1}, to_f32_bytes(v));
    };
    auto add_hc = [&](const std::string & prefix) {
        add_f32v(prefix + "_read.weight", S, 0.5f, 0.1f);
        add_f32v(prefix + "_write.weight", S, 1.0f, 0.1f);
        std::vector<float> mat(size_t(S * S), 0.0f);
        for (int s = 0; s < S; ++s) mat[size_t(s * S + s)] = 0.95f;
        gf.add_tensor(prefix + "_mix.weight", GGML_F32, {uint64_t(S), uint64_t(S), 1, 1}, to_f32_bytes(mat));
    };
    auto add_mxfp4_exps_4d = [&](const std::string & pl) {
        std::vector<char> up_all, dn_all;
        for (int e = 0; e < E; ++e) {
            const auto q1 = quantize_mxfp4_both(frng.vec(size_t(Fe) * size_t(L), 0.2f), Fe, L);
            const auto q2 = quantize_mxfp4_both(frng.vec(size_t(L) * size_t(Fe), 0.2f), L, Fe);
            up_all.insert(up_all.end(), q1.ggml_bytes.begin(), q1.ggml_bytes.end());
            dn_all.insert(dn_all.end(), q2.ggml_bytes.begin(), q2.ggml_bytes.end());
        }
        gf.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4, {uint64_t(L), uint64_t(Fe), uint64_t(E), 1}, up_all);
        gf.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4, {uint64_t(Fe), uint64_t(L), uint64_t(E), 1}, dn_all);
    };

    add_q8("token_embd.weight", V, D, 0.3f);
    add_q8("output.weight", V, D, 0.2f);
    add_f32v("output_norm.weight", D, 1.0f, 0.05f);
    add_f32v("hc_head_read.weight", S, 0.5f, 0.1f);

    for (int b = 0; b < 4; ++b) {
        const std::string pl = "blk." + std::to_string(b) + ".";
        add_f32v(pl + "attn_norm.weight", D, 1.0f, 0.05f);
        add_hc(pl + "hc_attn");
        if (b != 2) {
            add_q8(pl + "attn_q.weight", gh * gdk, D);
            add_q8(pl + "attn_k.weight", gh * gr * gdk, D);
            add_q8(pl + "attn_v.weight", gh * gr * gdv, D);
            add_q8(pl + "attn_output.weight", D, gh * gdv);
            add_q8(pl + "attn_gate.weight", gh * gdv, D);
            add_q8(pl + "ssm_alpha.weight", gh, D);
            add_q8(pl + "ssm_beta.weight", gh * gr, D);
            add_f32v(pl + "ssm_a.weight", gh, -2.0f, 0.2f);
            add_f32v(pl + "ssm_dt.bias", gh, 14.0f, 1.0f);  // forces softplus(alpha+dt)*a < -20.0 -> exercises decay_min clamp!
            add_f32v(pl + "ssm_norm.weight", gh * gdv, 1.0f, 0.05f);
            const uint64_t ch = uint64_t(gh * (gdk + gr * (gdk + gdv)));
            gf.add_tensor(pl + "ssm_conv1d.weight", GGML_F32, {uint64_t(ck), ch, 1, 1},
                          to_f32_bytes(frng.vec(size_t(ck) * size_t(ch), 0.2f)));
        } else {
            add_q8(pl + "attn_q.weight", nh * hd, D);
            add_q8(pl + "attn_k.weight", hd, D);
            add_q8(pl + "attn_v.weight", hd, D);
            add_q8(pl + "attn_output.weight", D, nh * hd);
            add_f32v(pl + "indexer.q_norm.weight", D, 1.0f, 0.05f);
            add_f32v(pl + "indexer.q_norm.bias", D, 0.0f, 0.05f);
            add_f32v(pl + "indexer.k_norm.weight", id, 1.0f, 0.05f);
            add_f32v(pl + "indexer.k_norm.bias", id, 0.0f, 0.05f);
            add_q8(pl + "indexer.attn_q_b.weight", ih * id, D);
            add_q8(pl + "indexer.attn_k.weight", id, D);
            add_q8(pl + "indexer.proj.weight", ih, D);
        }
        if (b == 0) {
            add_f32v(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
            add_hc(pl + "hc_ffn");
            add_q8(pl + "ffn_up.weight", Fd, D);
            add_q8(pl + "ffn_down.weight", D, Fd);
        } else if (b == 2) {
            add_f32v(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
            add_hc(pl + "hc_ffn");
            add_f32v(pl + "hc_moe_read.weight", S, 0.5f, 0.1f);
            add_f32v(pl + "ffn_pre_exp_norm.weight", D, 1.0f, 0.05f);
            add_q8(pl + "ffn_gate_inp.weight", E, D);
            add_f32v(pl + "exp_probs_b.bias", E, 0.0f, 1.0f);  // strong bias to distinguish logit-space vs score-space routing
            add_q8(pl + "ffn_latent_down.weight", L, D);
            add_q8(pl + "ffn_latent_up.weight", D, L);
            add_f32v(pl + "ffn_routed_norm.weight", L, 1.0f, 0.05f);
            add_q8(pl + "ffn_up_shexp.weight", Fe, D);
            add_q8(pl + "ffn_down_shexp.weight", D, Fe);
            add_mxfp4_exps_4d(pl);
        }
    }
    // Flash-style blk.4 post-attention MTP (intentionally omits blk.4.ffn_pre_exp_norm.weight!)
    {
        const std::string pl = "blk.4.";
        add_f32v(pl + "nextn.enorm.weight", D, 1.0f, 0.05f);
        add_f32v(pl + "nextn.hnorm.weight", D, 1.0f, 0.05f);
        add_q8(pl + "nextn.eh_proj.weight", D, 2 * D);
        add_f32v(pl + "nextn.shared_head_norm.weight", D, 1.0f, 0.05f);
        add_f32v(pl + "attn_norm.weight", D, 1.0f, 0.05f);
        add_q8(pl + "attn_q.weight", nh * hd, D);
        add_q8(pl + "attn_k.weight", hd, D);
        add_q8(pl + "attn_v.weight", hd, D);
        add_q8(pl + "attn_output.weight", D, nh * hd);
        add_f32v(pl + "indexer.q_norm.weight", D, 1.0f, 0.05f);
        add_f32v(pl + "indexer.q_norm.bias", D, 0.0f, 0.05f);
        add_f32v(pl + "indexer.k_norm.weight", id, 1.0f, 0.05f);
        add_f32v(pl + "indexer.k_norm.bias", id, 0.0f, 0.05f);
        add_q8(pl + "indexer.attn_q_b.weight", ih * id, D);
        add_q8(pl + "indexer.attn_k.weight", id, D);
        add_q8(pl + "indexer.proj.weight", ih, D);
        add_f32v(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
        add_q8(pl + "ffn_gate_inp.weight", E, D);
        add_f32v(pl + "exp_probs_b.bias", E, 0.0f, 0.05f);
        add_q8(pl + "ffn_latent_down.weight", L, D);
        add_q8(pl + "ffn_latent_up.weight", D, L);
        add_f32v(pl + "ffn_routed_norm.weight", L, 1.0f, 0.05f);
        add_q8(pl + "ffn_up_shexp.weight", Fe, D);
        add_q8(pl + "ffn_down_shexp.weight", D, Fe);
        add_mxfp4_exps_4d(pl);
    }

    const auto p_flash = dir / "flash_style.gguf";
    gf.write(p_flash);
    const GgufFile g_fl = gguf_open(p_flash.string());
    const NemoChonkConfig cfg_fl = nemochonk_parse_config(g_fl);
    nemochonk_validate_schema(g_fl, cfg_fl);
    CHECK(cfg_fl.has_mtp && cfg_fl.mtp_blk_layout);
    CHECK(cfg_fl.router_bias_on_logits && cfg_fl.gdp_decay_min == -20.0f);
    CHECK(nemochonk_default_chunk(5632) == kNemoChonkLargeChunk);
    CHECK(nemochonk_default_chunk(3072) == kNemoChonkChunk);
    const auto plan_fl = nemochonk_plan_vram(g_fl, cfg_fl, 64, true);
    CHECK(plan_fl.scratch_per_rank_bytes > 0);
    // Q8_0 cols % 64 == 0 loads as compact Q8E (34 B/32 weights); cols % 64 != 0 expands 34->36 as I8H.
    CHECK(plan_fl.head_bytes == g_fl.tensors.at("output.weight").bytes);
    CHECK(nemochonk_dense_vram_bytes(g_fl, "blk.0.attn_output.weight") >
          g_fl.tensors.at("blk.0.attn_output.weight").bytes);  // GDP wo cols=32 -> I8H 36/34 expansion
    CHECK(plan_fl.non_expert_bytes > 0 && plan_fl.routed_expert_bytes > 0);
    // Super-window planner unit checks (pure CPU; Flash 422B dimensions: H=5632, S=3, L=1536, K=10, chunk=512)
    CHECK(nemochonk_choose_super_window(512, 512, 16384, 5632, 3, 1536, 10, uint64_t(1) << 30, uint64_t(16) << 30, 512) == 0);
    // 2-chunk prompts (chunk < total < 2*chunk) run in 1 super-window if total fits, else fall back to 0.
    CHECK(nemochonk_choose_super_window(1023, 512, 16384, 5632, 3, 1536, 10, uint64_t(1) << 30, uint64_t(16) << 30, 512) == 1023);
    CHECK(nemochonk_choose_super_window(738, 512, 16384, 5632, 3, 1536, 10, uint64_t(1) << 30, uint64_t(16) << 30, 512) == 738);
    CHECK(nemochonk_choose_super_window(1023, 512, 16384, 5632, 3, 1536, 10, uint64_t(260) << 20, uint64_t(16) << 30, 512) == 0);
    CHECK(nemochonk_choose_super_window(16384, 512, 16384, 5632, 3, 1536, 10, uint64_t(768) << 20, uint64_t(6) << 30, 512) == 16384);
    const int stepped = nemochonk_choose_super_window(16384, 512, 16384, 5632, 3, 1536, 10, uint64_t(360) << 20, uint64_t(6) << 30, 512);
    CHECK(stepped >= 1024 && stepped < 16384 && (stepped % 512) == 0);
    // Verify step-down from w in (2*chunk, 4*chunk) does not skip 2*chunk
    const uint64_t fit_2c = (uint64_t(256) << 20) + nemochonk_super_prefill_dev_bytes(1024, 1536, 10, 5120, 512, 512);
    CHECK(nemochonk_choose_super_window(1536, 512, 16384, 5632, 3, 1536, 10, fit_2c, uint64_t(6) << 30, 512) == 1024);
    // Verify nvme_stage_bytes accounting and uint64_t saturation
    const uint64_t h_base = nemochonk_super_prefill_host_bytes(1024, 5632, 3, 10, 512, 0);
    const uint64_t nvme_ring = uint64_t(180) << 20;
    CHECK(nemochonk_super_prefill_host_bytes(1024, 5632, 3, 10, 512, nvme_ring) == h_base + nvme_ring);
    CHECK(nemochonk_super_prefill_host_bytes(1024, 5632, 3, 10, 512, std::numeric_limits<uint64_t>::max()) ==
          std::numeric_limits<uint64_t>::max());
    const uint64_t tight_host = (uint64_t(512) << 20) + h_base + (uint64_t(16) << 20);
    CHECK(nemochonk_choose_super_window(2048, 512, 16384, 5632, 3, 1536, 10, uint64_t(1) << 30, tight_host, 512, 0) == 1024);
    CHECK(nemochonk_choose_super_window(2048, 512, 16384, 5632, 3, 1536, 10, uint64_t(1) << 30, tight_host, 512, nvme_ring) == 0);
    NemoChonkCpuRef ref_fl(g_fl, cfg_fl);
    const auto logits_fl = ref_fl.forward_sequence(ids);
    CHECK(logits_fl.size() == ids.size() * size_t(V));
    for (float v : logits_fl) CHECK(std::isfinite(v));
    // Verify logit-space bias genuinely differs from score-space bias on this fixture.
    NemoChonkConfig cfg_score = cfg_fl;
    cfg_score.router_bias_on_logits = false;
    NemoChonkCpuRef ref_score(g_fl, cfg_score);
    CHECK(max_abs_diff(logits_fl, ref_score.forward_sequence(ids)) > 1e-4);

#ifdef NEMOCHONK_TEST_CUDA
    EngineOptions opt_no_mtp, opt_mtp;
    opt_no_mtp.fit = false; opt_no_mtp.fit_target_mb = 64; opt_no_mtp.no_mtp = true;
    opt_mtp.fit = false; opt_mtp.fit_target_mb = 64; opt_mtp.native_mtp = true;

    std::vector<uint32_t> u_ids(ids.begin(), ids.end());
    auto eng_fl = make_nemochonk_engine(g_fl, cfg_fl, 64, {0, uint32_t(cfg_fl.n_layer)}, {},
                                        size_t(8) << 20, size_t(64) << 20);
    std::vector<float> gpu_fl(ids.size() * size_t(V));
    for (size_t t = 0; t < u_ids.size(); ++t) {
        (void)eng_fl->step(u_ids[t], uint32_t(t), true, nullptr);
        CHECK(cudaMemcpy(gpu_fl.data() + t * size_t(V), eng_fl->logits(), size_t(V) * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    eng_fl.reset();
    const double d_fl = max_abs_diff(logits_fl, gpu_fl);
    const double c_fl = cosine_sim(logits_fl, gpu_fl);
    std::fprintf(stderr, "nemochonk-parity [flash-q8-4d-postattn-mtp] step: max_abs=%.6f cos=%.7f\n", d_fl, c_fl);
    CHECK(d_fl < 0.05 && c_fl > 0.999);

    Model m_base(p_flash.string(), "", 64, 1, opt_no_mtp);
    m_base.set_ignore_eos(true);
    const auto gen_base = m_base.generate_spec(u_ids, 8, -1, nullptr);
    Model m_mtp(p_flash.string(), "", 64, 1, opt_mtp);
    m_mtp.set_ignore_eos(true);
    uint64_t st_fl[5] = {};
    const auto gen_mtp = m_mtp.generate_spec(u_ids, 8, 2, st_fl);
    CHECK(st_fl[1] > 0);
    CHECK(gen_mtp == gen_base);
    CHECK(m_mtp.generate_spec(u_ids, 8, 4, nullptr) == gen_base);
    CHECK(m_mtp.generate_spec(u_ids, 1, 2, nullptr) == m_base.generate_spec(u_ids, 1, -1, nullptr));
    std::fprintf(stderr, "nemochonk-parity [flash-q8-4d-postattn-mtp] MTP: EXACT (drafted=%llu accepted=%llu)\n",
                 (unsigned long long)st_fl[1], (unsigned long long)st_fl[2]);

    // Live layer-outer super-window prefill parity: partial-bank (3/6 slots -> super-window W=2100 > 2*chunk=2048)
    // vs full-bank (6/6 slots -> chunked prefill), including MTP KV-only fast path AND mid-super-window
    // `[INST]` (pc_sys @ 300) / `[/INST]` (pc_anchor @ 1501) snapshot capture & prefix reuse (B.1).
    {
        const uint32_t sw_len = 2100;
        const uint32_t sw_ctx = 2200;
        std::vector<uint32_t> long_ids(sw_len);
        for (uint32_t i = 0; i < sw_len; ++i) long_ids[i] = uint32_t(5 + (i % 48));
        long_ids[300] = 3u;   // [INST] -> mid-SW sys_target = 300
        long_ids[1500] = 4u;  // [/INST] -> mid-SW anchor_target = 1501

        const size_t one_slot_b = (g_fl.tensors.at("blk.2.ffn_up_exps.weight").bytes +
                                   g_fl.tensors.at("blk.2.ffn_down_exps.weight").bytes) / size_t(E);
        const size_t n_moe_tot = size_t(cfg_fl.n_moe_layers() + (cfg_fl.has_mtp ? 1 : 0));
        const size_t partial_budget = n_moe_tot * one_slot_b * 3u;  // 3/6 slots -> forces super-window
        const size_t full_budget = size_t(16) << 20;                // 6/6 slots -> chunked full-bank

        auto eng_full = make_nemochonk_engine(g_fl, cfg_fl, sw_ctx, {0, uint32_t(cfg_fl.n_layer)}, {},
                                              full_budget, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
        auto eng_super = make_nemochonk_engine(g_fl, cfg_fl, sw_ctx, {0, uint32_t(cfg_fl.n_layer)}, {},
                                               partial_budget, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
        eng_full->set_ignore_eos(true);
        eng_super->set_ignore_eos(true);
        eng_full->spec_begin(long_ids, 6, 2);
        std::vector<float> l_full, l_super;
        CHECK(eng_full->first_logits(l_full));
        while (eng_full->spec_advance()) {}
        uint64_t st_full[5] = {};
        const auto out_full = eng_full->spec_finish(st_full);

        eng_super->spec_begin(long_ids, 6, 2);
        CHECK(eng_super->first_logits(l_super));
        while (eng_super->spec_advance()) {}
        uint64_t st_sw[5] = {};
        const auto out_super = eng_super->spec_finish(st_sw);
        const double d_sw = max_abs_diff(l_full, l_super);
        const double c_sw = cosine_sim(l_full, l_super);
        std::fprintf(stderr, "nemochonk-parity [flash-super-window 2100t + mid-SW snaps + MTP]: max_abs=%.6f cos=%.7f drafted=%llu/%llu acc=%llu/%llu\n",
                     d_sw, c_sw, (unsigned long long)st_sw[1], (unsigned long long)st_full[1],
                     (unsigned long long)st_sw[2], (unsigned long long)st_full[2]);
        CHECK(st_sw[1] > 0 && st_sw[1] == st_full[1] && st_sw[2] == st_full[2]);
        CHECK(d_sw < 0.05 && c_sw > 0.9999);
        CHECK(out_super == out_full);

        // Verify mid-SW pc_anchor (1501) and pc_sys (300) snapshots captured inside the single 2100t
        // super-window match chunked exactness on trunk logits, generated tokens, AND MTP draft/accept counts.
        auto check_snap_reuse = [&](size_t prefix_len, uint32_t suffix_base, const char * label) -> double {
            std::vector<uint32_t> p(long_ids.begin(), long_ids.begin() + ptrdiff_t(prefix_len));
            for (uint32_t i = 0; i < 24; ++i) p.push_back(uint32_t(suffix_base + (i % 30)));
            CHECK(eng_full->prefix_reuse(0, p) == uint32_t(prefix_len));
            CHECK(eng_super->prefix_reuse(0, p) == uint32_t(prefix_len));
            eng_full->spec_begin(p, 6, 2);
            std::vector<float> lf_s, ls_s;
            CHECK(eng_full->first_logits(lf_s));
            while (eng_full->spec_advance()) {}
            uint64_t sf[5] = {}, ss[5] = {};
            const auto of_s = eng_full->spec_finish(sf);
            eng_super->spec_begin(p, 6, 2);
            CHECK(eng_super->first_logits(ls_s));
            while (eng_super->spec_advance()) {}
            const auto os_s = eng_super->spec_finish(ss);
            const double d = max_abs_diff(lf_s, ls_s);
            CHECK(sf[1] > 0 && ss[1] == sf[1] && ss[2] == sf[2]);
            CHECK(d < 0.05 && cosine_sim(lf_s, ls_s) > 0.9999 && os_s == of_s);
            (void)label;
            return d;
        };
        const double da = check_snap_reuse(1501, 10u, "anchor");
        const double ds = check_snap_reuse(300, 15u, "sys");
        std::fprintf(stderr, "nemochonk-parity [flash-super-window mid-SW snaps reuse + MTP]: anchor(1501)=%.6f sys(300)=%.6f EXACT\n", da, ds);

        // Live single-chunk super-window parity (`in_vram_streams == true`, W = 96 <= chunk):
        // exercises ScopedStreamSlice with M=3 mid-SW cuts (sys=30, anchor=75), MTP ingest + snap capture,
        // AND the !ingest_mtp && do_sample last_stream apply_pending_moe path!
        {
            const uint32_t sc_len = 96;
            std::vector<uint32_t> sc_ids(sc_len);
            for (uint32_t i = 0; i < sc_len; ++i) sc_ids[i] = uint32_t(5 + ((i * 7u) % 45u));
            sc_ids[30] = 3u;
            sc_ids[74] = 4u;

            // Reference via chunked full-bank engine
            eng_full->spec_begin(sc_ids, 1, 2);
            std::vector<float> lsc_full;
            CHECK(eng_full->first_logits(lsc_full));
            (void)eng_full->spec_finish(nullptr);

            auto * nc_sw = dynamic_cast<NemoChonkCuda *>(eng_super.get());
            CHECK(nc_sw != nullptr);

            // (a) in_vram_streams with M=3 mid-SW cuts (sys=30, anchor=75) + ingest_mtp=true + do_sample=true
            nc_sw->spec_draft_limit = 2;
            const uint32_t tok_a = nc_sw->prefill_super_window(
                sc_ids.data(), 0, int(sc_len), /*do_sample=*/true, /*need_logits_on_rank0=*/true,
                /*client=*/true, /*ingest_mtp=*/true, sc_len, 0u, /*sys_target=*/30u, /*anchor_target=*/75u);
            std::vector<float> lsc_a(static_cast<size_t>(V));
            CHECK(cudaMemcpy(lsc_a.data(), nc_sw->scores, size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            const double d_sca = max_abs_diff(lsc_full, lsc_a);
            CHECK(d_sca < 0.05 && cosine_sim(lsc_full, lsc_a) > 0.9999);
            CHECK(nc_sw->pc_sys.pos == 30u && nc_sw->pc_sys.mtp_valid);
            CHECK(nc_sw->pc_anchor.pos == 75u && nc_sw->pc_anchor.mtp_valid);
            // Verify the mid-SW pc_anchor(75) snapshot captured inside in_vram_streams restores exact continuation!
            nc_sw->pc_seq = sc_ids;
            nc_sw->pc_imgs.clear();
            nc_sw->pc_live = false;
            nc_sw->pc_snap.pos = 0;
            std::vector<uint32_t> sc_cont(sc_ids.begin(), sc_ids.begin() + 75);
            for (uint32_t i = 0; i < 12; ++i) sc_cont.push_back(uint32_t(9 + i));
            CHECK(nc_sw->prefix_reuse(0, sc_cont) == 75u);
            eng_full->spec_begin(sc_cont, 4, 2);
            std::vector<float> lsc_cf, lsc_cs;
            CHECK(eng_full->first_logits(lsc_cf));
            while (eng_full->spec_advance()) {}
            uint64_t sc_sf[5] = {}, sc_ss[5] = {};
            const auto o_scf = eng_full->spec_finish(sc_sf);
            nc_sw->spec_begin(sc_cont, 4, 2);
            CHECK(nc_sw->first_logits(lsc_cs));
            while (nc_sw->spec_advance()) {}
            const auto o_scs = nc_sw->spec_finish(sc_ss);
            CHECK(sc_sf[1] > 0 && sc_ss[1] == sc_sf[1] && sc_ss[2] == sc_sf[2]);
            CHECK(max_abs_diff(lsc_cf, lsc_cs) < 0.05 && cosine_sim(lsc_cf, lsc_cs) > 0.9999 && o_scs == o_scf);

            // (b) in_vram_streams with M=1, ingest_mtp=false, do_sample=true (exercises last_stream apply_pending_moe)
            const uint32_t tok_b = nc_sw->prefill_super_window(
                sc_ids.data(), 0, int(sc_len), /*do_sample=*/true, /*need_logits_on_rank0=*/true,
                /*client=*/true, /*ingest_mtp=*/false, sc_len, 0u, 0u, 0u);
            std::vector<float> lsc_b(static_cast<size_t>(V));
            CHECK(cudaMemcpy(lsc_b.data(), nc_sw->scores, size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            const double d_scb = max_abs_diff(lsc_full, lsc_b);
            CHECK(tok_a == tok_b && d_scb < 0.05 && cosine_sim(lsc_full, lsc_b) > 0.9999);
            nc_sw->pc_drop_all();
            std::fprintf(stderr, "nemochonk-parity [flash-super-window in_vram_streams 96t M=3+MTP & M=1]: max_abs=%.6f/%.6f EXACT\n",
                         d_sca, d_scb);
        }

        // Live 2-chunk super-window parity (chunk < W < 2*chunk, e.g. 1025 = 1024 + 1 sub-chunk!)
        const uint32_t sw2_len = 1025;
        std::vector<uint32_t> two_chunk_ids(sw2_len);
        for (uint32_t i = 0; i < sw2_len; ++i) two_chunk_ids[i] = uint32_t(5 + (i % 47));
        eng_full->spec_begin(two_chunk_ids, 4, 2);
        std::vector<float> l2_full, l2_super;
        CHECK(eng_full->first_logits(l2_full));
        while (eng_full->spec_advance()) {}
        const auto o2_full = eng_full->spec_finish(nullptr);

        eng_super->spec_begin(two_chunk_ids, 4, 2);
        CHECK(eng_super->first_logits(l2_super));
        while (eng_super->spec_advance()) {}
        const auto o2_super = eng_super->spec_finish(nullptr);
        const double d_sw2 = max_abs_diff(l2_full, l2_super);
        const double c_sw2 = cosine_sim(l2_full, l2_super);
        std::fprintf(stderr, "nemochonk-parity [flash-super-window 2-chunk 1025t]: max_abs=%.6f cos=%.7f\n", d_sw2, c_sw2);
        CHECK(d_sw2 < 0.05 && c_sw2 > 0.9999);
        CHECK(o2_super == o2_full);
    }

    // Single-process in-process --split layer parity across local GPUs (no NCCL):
    // verifies MTP decode, prefix cache reuse, prompt-image relay to rank last, and clean thread teardown.
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev >= 2 && device_caps(1).mma_m16n8) {
        EngineOptions opt_inproc;
        opt_inproc.split_layers = true;
        opt_inproc.native_mtp = true;
        opt_inproc.fit = false;
        opt_inproc.split_at = {2};
        Model m_ip(p_flash.string(), "", 64, 1, opt_inproc);
        m_ip.set_ignore_eos(true);

        uint64_t st_ip[5] = {};
        const auto gen_ip = m_ip.generate_spec(u_ids, 8, 2, st_ip);
        CHECK(st_ip[1] == st_fl[1] && st_ip[2] == st_fl[2]);
        CHECK(gen_ip == gen_base);

        // Turn 2 live prefix cache reuse across in-process ranks (full Turn 1 prompt + reply + new user suffix)
        std::vector<uint32_t> u_turn2 = u_ids;
        u_turn2.insert(u_turn2.end(), gen_base.begin(), gen_base.end());
        u_turn2.push_back(15);
        u_turn2.push_back(22);
        CHECK(m_ip.prefix_reuse(0, u_turn2) == uint32_t(u_ids.size() + gen_base.size() - 1u));
        uint64_t st_ref_t2[5] = {}, st_ip_t2[5] = {};
        const auto ref_turn2 = m_mtp.generate_spec(u_turn2, 6, 2, st_ref_t2);
        const auto ip_turn2 = m_ip.generate_spec(u_turn2, 6, 2, st_ip_t2);
        CHECK(st_ip_t2[1] == st_ref_t2[1] && st_ip_t2[2] == st_ref_t2[2]);
        CHECK(ip_turn2 == ref_turn2);

        // Multimodal prompt images relayed from rank 0 -> rank last over InProcTransport
        std::vector<float> img_emb(size_t(4) * size_t(D));
        for (size_t i = 0; i < img_emb.size(); ++i) img_emb[i] = 0.05f * std::sin(float(i) * 0.13f);
        struct DevImgGuard {
            float * p = nullptr;
            ~DevImgGuard() { if (p) cudaFree(p); }
        } d_img;
        CHECK(cudaSetDevice(0) == cudaSuccess);
        CHECK(cudaMalloc(&d_img.p, img_emb.size() * sizeof(float)) == cudaSuccess);
        CHECK(cudaMemcpy(d_img.p, img_emb.data(), img_emb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        std::vector<uint32_t> img_ids = {1, 4, 10, 10, 12, 13, 8, 17};
        const std::vector<Model::PromptImage> ims = {{2u, 2, 2, d_img.p, 0x123456789abcdef0ull}};
        uint64_t st_ref_img[5] = {}, st_ip_img[5] = {};
        m_mtp.set_prompt_images(ims);
        const auto ref_img = m_mtp.generate_spec(img_ids, 6, 2, st_ref_img);
        m_ip.set_prompt_images(ims);
        const auto ip_img = m_ip.generate_spec(img_ids, 6, 2, st_ip_img);
        CHECK(st_ref_img[1] > 0 && st_ip_img[1] == st_ref_img[1] && st_ip_img[2] == st_ref_img[2]);
        CHECK(ip_img == ref_img);
        std::fprintf(stderr, "nemochonk-parity [flash-q8-4d-postattn-mtp] 2-GPU in-process --split layer (MTP+cache+vision): EXACT\n");
    }
#endif

    // Mixed dense + heterogeneous routed-expert parity tests:
    // - IQ4_NL on GDP q/k/v/gate/o (exercises gdp_qk_fused + gdp_vg_fused in IQ4L) + BF16 ssm_alpha/beta (gdp_ab_fused)
    // - Q6_K on dense FFN, shared experts, latent up/down, DSA q/o, and lm_head (exercises tile_dense -> K6T)
    // - Heterogeneous 4-D routed experts: trunk IQ2_XXS or IQ3_XXS + post-attention MTP blk.4 MXFP4
    //   (exercises 2-class HostExpertTier + AVX2 HostTierCpuExec iq2xxs/iq3xxs/mxfp4 + transient scratch + 2-GPU split).
    auto run_mixed_quant_variant = [&](uint32_t trunk_exp_type, const char * tag, [[maybe_unused]] bool test_2gpu) {
        Rng mrng;
        mrng.state = (trunk_exp_type == GGML_IQ2_XXS) ? 0x9e3779b97f4a7c15ull : 0xd1b54a32d192ed03ull;
        auto next_u8 = [&]() -> uint8_t { return uint8_t(mrng.next_u32() >> 24); };
        auto put_u16 = [](char * dst, uint16_t v) { std::memcpy(dst, &v, 2); };

        auto make_iq4nl = [&](int rows, int cols, float d_scale = 0.0005f) {
            CHECK(cols % 32 == 0);
            const size_t nb = size_t(rows) * size_t(cols / 32);
            std::vector<char> out(nb * 18u);
            const uint16_t dh = f32_to_f16_bits(d_scale);
            for (size_t b = 0; b < nb; ++b) {
                char * p = out.data() + b * 18u;
                put_u16(p, dh);
                for (size_t j = 2; j < 18u; ++j) p[j] = char(next_u8());
            }
            return out;
        };
        auto make_q6k = [&](int rows, int cols, float d_scale = 0.0002f) {
            CHECK(cols % 256 == 0);
            const size_t nb = size_t(rows) * size_t(cols / 256);
            std::vector<char> out(nb * 210u);
            const uint16_t dh = f32_to_f16_bits(d_scale);
            for (size_t b = 0; b < nb; ++b) {
                char * p = out.data() + b * 210u;
                for (size_t j = 0; j < 192u; ++j) p[j] = char(next_u8());
                for (size_t j = 0; j < 16u; ++j) p[192u + j] = char(int8_t(int(next_u8() % 31u) - 15));
                put_u16(p + 208u, dh);
            }
            return out;
        };
        auto make_iq_exp = [&](uint32_t ty, int rows, int cols, int n_exp) {
            CHECK(cols % 256 == 0);
            const size_t blk_b = (ty == GGML_IQ2_XXS) ? 66u : 98u;
            const float d_scale = (ty == GGML_IQ2_XXS) ? 0.0012f : 0.0010f;
            const uint16_t dh = f32_to_f16_bits(d_scale);
            const size_t nb = size_t(n_exp) * size_t(rows) * size_t(cols / 256);
            std::vector<char> out(nb * blk_b);
            for (size_t b = 0; b < nb; ++b) {
                char * p = out.data() + b * blk_b;
                put_u16(p, dh);
                for (size_t j = 2; j < blk_b; ++j) p[j] = char(next_u8());
            }
            return out;
        };
        auto make_mxfp4_exp = [&](int rows, int cols, int n_exp) {
            CHECK(cols % 32 == 0);
            const size_t nb = size_t(n_exp) * size_t(rows) * size_t(cols / 32);
            std::vector<char> out(nb * 17u);
            for (size_t b = 0; b < nb; ++b) {
                char * p = out.data() + b * 17u;
                p[0] = char(uint8_t(120u + (next_u8() & 1u)));  // 2^-7 .. 2^-6 -> bounded weights
                for (size_t j = 1; j < 17u; ++j) p[j] = char(next_u8());
            }
            return out;
        };

        // Dimensions: D=256 (%256), nh*hd=256, gh*gdv=256, L=512, Fe=1024, Fd=1024, E=36, K=2.
        // Gives slot_total >= 1 MiB (2 trunk MoE + 1 MTP MoE) so 2-class HostExpertTier + AVX2 HostTierCpuExec activate!
        const int MD = 256, MV = 64, MS = 3;
        const int m_nh = 4, m_hd = 64, m_ih = 4, m_id = 32, m_topk = 8;
        const int m_gh = 4, m_gdk = 64, m_gdv = 64, m_gr = 3, m_ck = 4;
        const int ME = 36, MK = 2, ML = 512, MFe = 1024, MFd = 1024;

        GgufWriter mg;
        mg.kv_str("general.architecture", "nemochonk");
        mg.kv_u32("nemochonk.block_count", 5);  // 4 trunk (blk.0 dense, blk.1 GDP+MoE, blk.2 DSA+MoE, blk.3 GDP) + blk.4 MTP
        mg.kv_u32("nemochonk.nextn_predict_layers", 1);
        mg.kv_u32("nemochonk.context_length", 128);
        mg.kv_u32("nemochonk.embedding_length", MD);
        mg.kv_u32("nemochonk.vocab_size", MV);
        mg.kv_u32("nemochonk.attention.head_count", m_nh);
        mg.kv_u32_arr("nemochonk.attention.head_count_kv", {0, 0, 1, 0, 1});
        mg.kv_u32("nemochonk.attention.key_length", m_hd);
        mg.kv_u32("nemochonk.attention.value_length", m_hd);
        mg.kv_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
        mg.kv_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
        mg.kv_u32("nemochonk.attention.indexer.head_count", m_ih);
        mg.kv_u32("nemochonk.attention.indexer.key_length", m_id);
        mg.kv_u32("nemochonk.attention.indexer.top_k", m_topk);
        mg.kv_u32("nemochonk.ssm.conv_kernel", m_ck);
        mg.kv_u32("nemochonk.ssm.group_count", m_gh);
        mg.kv_u32("nemochonk.ssm.state_size", m_gdk);
        mg.kv_u32("nemochonk.ssm.inner_size", m_gh * m_gdv);
        mg.kv_f32("nemochonk.ssm.decay_min", -20.0f);
        mg.kv_u32("nemochonk.hyper_connection.count", MS);
        mg.kv_u32("nemochonk.expert_count", ME);
        mg.kv_u32("nemochonk.expert_used_count", MK);
        mg.kv_u32("nemochonk.expert_shared_count", 1);
        mg.kv_u32("nemochonk.moe_latent_size", ML);
        mg.kv_f32("nemochonk.expert_weights_scale", TinyDims::routed_scale);
        mg.kv_u32("nemochonk.expert_weights_norm", 1);
        mg.kv_str("nemochonk.router_bias_space", "logit");
        mg.kv_f32("nemochonk.squared_relu_tanh_clamp_scale", TinyDims::relu_clamp);
        mg.kv_u32_arr("nemochonk.feed_forward_length", {uint32_t(MFd), 0, 0, 0, 0});
        mg.kv_u32_arr("nemochonk.expert_feed_forward_length", {0, uint32_t(MFe), uint32_t(MFe), 0, uint32_t(MFe)});
        mg.kv_u32("tokenizer.ggml.eos_token_id", 2);

        auto add_bf16 = [&](const std::string & name, int rows, int cols, float scale = 0.08f) {
            mg.add_tensor(name, GGML_BF16, {uint64_t(cols), uint64_t(rows), 1, 1},
                          to_bf16_bytes(mrng.vec(size_t(rows) * size_t(cols), scale)));
        };
        auto add_f32m = [&](const std::string & name, int rows, int cols, float scale = 0.08f) {
            mg.add_tensor(name, GGML_F32, {uint64_t(cols), uint64_t(rows), 1, 1},
                          to_f32_bytes(mrng.vec(size_t(rows) * size_t(cols), scale)));
        };
        auto add_iq4 = [&](const std::string & name, int rows, int cols) {
            mg.add_tensor(name, GGML_IQ4_NL, {uint64_t(cols), uint64_t(rows), 1, 1}, make_iq4nl(rows, cols));
        };
        auto add_q6 = [&](const std::string & name, int rows, int cols) {
            mg.add_tensor(name, GGML_Q6_K, {uint64_t(cols), uint64_t(rows), 1, 1}, make_q6k(rows, cols));
        };
        auto add_mf32v = [&](const std::string & name, int n, float bias = 0.0f, float scale = 0.05f) {
            auto v = mrng.vec(size_t(n), scale);
            for (float & x : v) x += bias;
            mg.add_tensor(name, GGML_F32, {uint64_t(n), 1, 1, 1}, to_f32_bytes(v));
        };
        auto add_mhc = [&](const std::string & prefix) {
            add_mf32v(prefix + "_read.weight", MS, 0.5f, 0.1f);
            add_mf32v(prefix + "_write.weight", MS, 1.0f, 0.1f);
            std::vector<float> mat(size_t(MS * MS), 0.0f);
            for (int s = 0; s < MS; ++s) mat[size_t(s * MS + s)] = 0.95f;
            mg.add_tensor(prefix + "_mix.weight", GGML_F32, {uint64_t(MS), uint64_t(MS), 1, 1}, to_f32_bytes(mat));
        };

        add_bf16("token_embd.weight", MV, MD, 0.25f);
        add_q6("output.weight", MV, MD);  // Q6_K -> tiled to K6T
        add_mf32v("output_norm.weight", MD, 1.0f, 0.05f);
        add_mf32v("hc_head_read.weight", MS, 0.5f, 0.1f);

        for (int b = 0; b < 4; ++b) {
            const std::string pl = "blk." + std::to_string(b) + ".";
            add_mf32v(pl + "attn_norm.weight", MD, 1.0f, 0.05f);
            add_mhc(pl + "hc_attn");
            if (b != 2) {
                // GDP: IQ4_NL on q/k/v/gate/o (gdp_qk_fused + gdp_vg_fused) + BF16 on alpha/beta (gdp_ab_fused)
                add_iq4(pl + "attn_q.weight", m_gh * m_gdk, MD);
                add_iq4(pl + "attn_k.weight", m_gh * m_gr * m_gdk, MD);
                add_iq4(pl + "attn_v.weight", m_gh * m_gr * m_gdv, MD);
                add_iq4(pl + "attn_output.weight", MD, m_gh * m_gdv);
                add_iq4(pl + "attn_gate.weight", m_gh * m_gdv, MD);
                add_bf16(pl + "ssm_alpha.weight", m_gh, MD);
                add_bf16(pl + "ssm_beta.weight", m_gh * m_gr, MD);
                add_mf32v(pl + "ssm_a.weight", m_gh, -1.5f, 0.2f);
                add_mf32v(pl + "ssm_dt.bias", m_gh, 0.5f, 0.2f);
                add_mf32v(pl + "ssm_norm.weight", m_gh * m_gdv, 1.0f, 0.05f);
                const uint64_t ch = uint64_t(m_gh * (m_gdk + m_gr * (m_gdk + m_gdv)));
                mg.add_tensor(pl + "ssm_conv1d.weight", GGML_F32, {uint64_t(m_ck), ch, 1, 1},
                              to_f32_bytes(mrng.vec(size_t(m_ck) * size_t(ch), 0.15f)));
            } else {
                // DSA: Q6_K on q/o (tiled to K6T) + BF16 on k/v/indexer.*
                add_q6(pl + "attn_q.weight", m_nh * m_hd, MD);
                add_bf16(pl + "attn_k.weight", m_hd, MD);
                add_bf16(pl + "attn_v.weight", m_hd, MD);
                add_q6(pl + "attn_output.weight", MD, m_nh * m_hd);
                add_mf32v(pl + "indexer.q_norm.weight", MD, 1.0f, 0.05f);
                add_mf32v(pl + "indexer.q_norm.bias", MD, 0.0f, 0.05f);
                add_mf32v(pl + "indexer.k_norm.weight", m_id, 1.0f, 0.05f);
                add_mf32v(pl + "indexer.k_norm.bias", m_id, 0.0f, 0.05f);
                add_bf16(pl + "indexer.attn_q_b.weight", m_ih * m_id, MD);
                add_bf16(pl + "indexer.attn_k.weight", m_id, MD);
                add_bf16(pl + "indexer.proj.weight", m_ih, MD);
            }
            if (b == 0) {
                add_mf32v(pl + "ffn_norm.weight", MD, 1.0f, 0.05f);
                add_mhc(pl + "hc_ffn");
                add_q6(pl + "ffn_up.weight", MFd, MD);
                add_q6(pl + "ffn_down.weight", MD, MFd);
            } else if (b == 1 || b == 2) {
                add_mf32v(pl + "ffn_norm.weight", MD, 1.0f, 0.05f);
                add_mhc(pl + "hc_ffn");
                add_mf32v(pl + "hc_moe_read.weight", MS, 0.5f, 0.1f);
                add_mf32v(pl + "ffn_pre_exp_norm.weight", MD, 1.0f, 0.05f);
                add_f32m(pl + "ffn_gate_inp.weight", ME, MD, 0.15f);
                add_mf32v(pl + "exp_probs_b.bias", ME, 0.0f, 0.25f);
                add_q6(pl + "ffn_latent_down.weight", ML, MD);
                add_q6(pl + "ffn_latent_up.weight", MD, ML);
                add_mf32v(pl + "ffn_routed_norm.weight", ML, 1.0f, 0.05f);
                add_q6(pl + "ffn_up_shexp.weight", MFe, MD);
                add_q6(pl + "ffn_down_shexp.weight", MD, MFe);
                mg.add_tensor(pl + "ffn_up_exps.weight", trunk_exp_type,
                              {uint64_t(ML), uint64_t(MFe), uint64_t(ME), 1}, make_iq_exp(trunk_exp_type, MFe, ML, ME));
                mg.add_tensor(pl + "ffn_down_exps.weight", trunk_exp_type,
                              {uint64_t(MFe), uint64_t(ML), uint64_t(ME), 1}, make_iq_exp(trunk_exp_type, ML, MFe, ME));
            }
        }
        // Post-attention MTP blk.4 with native MXFP4 routed experts (different slot size -> 2-class HostExpertTier!)
        {
            const std::string pl = "blk.4.";
            add_mf32v(pl + "nextn.enorm.weight", MD, 1.0f, 0.05f);
            add_mf32v(pl + "nextn.hnorm.weight", MD, 1.0f, 0.05f);
            add_bf16(pl + "nextn.eh_proj.weight", MD, 2 * MD);
            add_mf32v(pl + "nextn.shared_head_norm.weight", MD, 1.0f, 0.05f);
            add_mf32v(pl + "attn_norm.weight", MD, 1.0f, 0.05f);
            add_q6(pl + "attn_q.weight", m_nh * m_hd, MD);
            add_bf16(pl + "attn_k.weight", m_hd, MD);
            add_bf16(pl + "attn_v.weight", m_hd, MD);
            add_q6(pl + "attn_output.weight", MD, m_nh * m_hd);
            add_mf32v(pl + "indexer.q_norm.weight", MD, 1.0f, 0.05f);
            add_mf32v(pl + "indexer.q_norm.bias", MD, 0.0f, 0.05f);
            add_mf32v(pl + "indexer.k_norm.weight", m_id, 1.0f, 0.05f);
            add_mf32v(pl + "indexer.k_norm.bias", m_id, 0.0f, 0.05f);
            add_bf16(pl + "indexer.attn_q_b.weight", m_ih * m_id, MD);
            add_bf16(pl + "indexer.attn_k.weight", m_id, MD);
            add_bf16(pl + "indexer.proj.weight", m_ih, MD);
            add_mf32v(pl + "ffn_norm.weight", MD, 1.0f, 0.05f);
            add_f32m(pl + "ffn_gate_inp.weight", ME, MD, 0.15f);
            add_mf32v(pl + "exp_probs_b.bias", ME, 0.0f, 0.25f);
            add_q6(pl + "ffn_latent_down.weight", ML, MD);
            add_q6(pl + "ffn_latent_up.weight", MD, ML);
            add_mf32v(pl + "ffn_routed_norm.weight", ML, 1.0f, 0.05f);
            add_q6(pl + "ffn_up_shexp.weight", MFe, MD);
            add_q6(pl + "ffn_down_shexp.weight", MD, MFe);
            mg.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4,
                          {uint64_t(ML), uint64_t(MFe), uint64_t(ME), 1}, make_mxfp4_exp(MFe, ML, ME));
            mg.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4,
                          {uint64_t(MFe), uint64_t(ML), uint64_t(ME), 1}, make_mxfp4_exp(ML, MFe, ME));
        }

        const auto p_mag = dir / (std::string("mixed_quant_") + tag + ".gguf");
        mg.write(p_mag);
        struct RemoveFileGuard {
            std::filesystem::path p;
            ~RemoveFileGuard() { std::error_code ec; std::filesystem::remove(p, ec); }
        } rm_guard{p_mag};

        const GgufFile gm = gguf_open(p_mag.string());
        const NemoChonkConfig cfg_m = nemochonk_parse_config(gm);
        nemochonk_validate_schema(gm, cfg_m);
        const auto plan_m = nemochonk_plan_vram(gm, cfg_m, 64, true);
        const uint64_t q6_raw_b = gm.tensors.at("output.weight").bytes;
        CHECK(plan_m.head_bytes == (q6_raw_b / 210u) * 212u + (q6_raw_b % 210u));
        CHECK(nemochonk_dense_vram_bytes(gm, "blk.0.attn_q.weight") == gm.tensors.at("blk.0.attn_q.weight").bytes);
        // Verify narrow IQ4_NL (cols % 128 != 0) expands 18 -> 36 B/32 (via Q8_0/I8H fallback in IQ4_NL::load).
        GgufFile g_iq4_narrow;
        g_iq4_narrow.tensors["narrow_iq4"].type = GGML_IQ4_NL;
        g_iq4_narrow.tensors["narrow_iq4"].ne = {64u, 16u};
        g_iq4_narrow.tensors["narrow_iq4"].bytes = 16u * 2u * 18u;
        CHECK(nemochonk_dense_vram_bytes(g_iq4_narrow, "narrow_iq4") == 16u * 2u * 36u);

        std::vector<int32_t> m_ids;
        m_ids.reserve(ids.size());
        for (int32_t tok : ids) m_ids.push_back(tok % MV);
        NemoChonkCpuRef ref_m(gm, cfg_m);
        const auto logits_cpu = ref_m.forward_sequence(m_ids);
        CHECK(logits_cpu.size() == m_ids.size() * size_t(MV));
        for (float v : logits_cpu) CHECK(std::isfinite(v));

#ifdef NEMOCHONK_TEST_CUDA
        std::vector<uint32_t> mu_ids(m_ids.begin(), m_ids.end());
        // 1) Full-VRAM step parity vs CPU FP32 reference (exercises K6T, IQ4L fused qk/vg, BF16 fused ab, IQ2_XXS/IQ3_XXS)
        {
            auto eng = make_nemochonk_engine(gm, cfg_m, 64, {0, uint32_t(cfg_m.n_layer)}, {},
                                             size_t(96) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/false);
            std::vector<float> gpu_step(mu_ids.size() * size_t(MV));
            for (size_t t = 0; t < mu_ids.size(); ++t) {
                (void)eng->step(mu_ids[t], uint32_t(t), true, nullptr);
                CHECK(cudaMemcpy(gpu_step.data() + t * size_t(MV), eng->logits(), size_t(MV) * sizeof(float),
                                 cudaMemcpyDeviceToHost) == cudaSuccess);
            }
            const double d_st = max_abs_diff(logits_cpu, gpu_step);
            const double c_st = cosine_sim(logits_cpu, gpu_step);
            std::fprintf(stderr, "nemochonk-parity [mixed-quant-%s] step vs CPU: max_abs=%.6f cos=%.7f\n", tag, d_st, c_st);
            CHECK(d_st < 0.08 && c_st > 0.999);

            // 2) Multi-token prefill (n=12 > max_matvec_cols=8) vs step parity (exercises K6T/IQ4L GEMM/dequant + split_2_f32)
            std::vector<uint32_t> pf_ids(12);
            for (size_t i = 0; i < pf_ids.size(); ++i) pf_ids[i] = uint32_t(3 + (i * 5) % (MV - 3));
            std::vector<float> l_step(static_cast<size_t>(MV));
            std::vector<float> l_pf;
            for (size_t t = 0; t < pf_ids.size(); ++t) {
                (void)eng->step(pf_ids[t], uint32_t(t), t + 1 == pf_ids.size(), nullptr);
            }
            CHECK(cudaMemcpy(l_step.data(), eng->logits(), size_t(MV) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            eng->spec_begin(pf_ids, 1, -1);
            CHECK(eng->first_logits(l_pf));
            (void)eng->spec_finish(nullptr);
            const double d_pf = max_abs_diff(l_step, l_pf);
            const double c_pf = cosine_sim(l_step, l_pf);
            std::fprintf(stderr, "nemochonk-parity [mixed-quant-%s] 12-tok prefill vs step: max_abs=%.6f cos=%.7f\n", tag, d_pf, c_pf);
            CHECK(d_pf < 0.08 && c_pf > 0.999);
        }

        // 3) Full-bank MTP exactness + partial-VRAM 2-class HostExpertTier + AVX2 HostTierCpuExec parity
        {
            const size_t trunk_slot_b = (gm.tensors.at("blk.1.ffn_up_exps.weight").bytes +
                                         gm.tensors.at("blk.1.ffn_down_exps.weight").bytes) / size_t(ME);
            const size_t mtp_slot_b = (gm.tensors.at("blk.4.ffn_up_exps.weight").bytes +
                                       gm.tensors.at("blk.4.ffn_down_exps.weight").bytes) / size_t(ME);
            // 4/36 slots (above min_bank K=2) -> forces VRAM misses into 2-class HostExpertTier + AVX2 CPU lane
            // on BOTH trunk IQ2_XXS/IQ3_XXS and MTP MXFP4 layers.
            const size_t partial_budget = (2u * trunk_slot_b + mtp_slot_b) * 4u;

            EngineOptions om_base, om_mtp;
            om_base.fit = false; om_base.fit_target_mb = 64; om_base.no_mtp = true;
            om_mtp.fit = false; om_mtp.fit_target_mb = 64; om_mtp.native_mtp = true;
            Model mb(p_mag.string(), "", 64, 1, om_base);
            Model mm(p_mag.string(), "", 64, 1, om_mtp);
            mb.set_ignore_eos(true);
            mm.set_ignore_eos(true);
            const auto gb = mb.generate_spec(mu_ids, 6, -1, nullptr);
            uint64_t stm[5] = {};
            const auto gm_out = mm.generate_spec(mu_ids, 6, 2, stm);
            CHECK(stm[1] > 0);
            CHECK(gm_out == gb);

            auto eng_full = make_nemochonk_engine(gm, cfg_m, 64, {0, uint32_t(cfg_m.n_layer)}, {},
                                                  size_t(96) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
            auto eng_part = make_nemochonk_engine(gm, cfg_m, 64, {0, uint32_t(cfg_m.n_layer)}, {},
                                                  partial_budget, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
            eng_full->set_ignore_eos(true);
            eng_part->set_ignore_eos(true);

            // Turn 1: warm VRAM banks + HostExpertTier and overflow MTP MXFP4 slots into CPU-lane (limit=12, drafts=2).
            std::vector<uint32_t> pf20(20);
            for (size_t i = 0; i < pf20.size(); ++i) pf20[i] = uint32_t(3 + (i * 7) % (MV - 3));
            std::vector<float> lf, lp;
            eng_full->spec_begin(pf20, 12, 2);
            CHECK(eng_full->first_logits(lf));
            while (eng_full->spec_advance()) {}
            const auto gf_out = eng_full->spec_finish(nullptr);

            eng_part->spec_begin(pf20, 12, 2);
            CHECK(eng_part->first_logits(lp));
            while (eng_part->spec_advance()) {}
            uint64_t stp[5] = {};
            const auto gp = eng_part->spec_finish(stp);
            CHECK(gf_out.size() == 12u && gp.size() == 12u && stp[1] > 0);
            const double d_pt = max_abs_diff(lf, lp);
            const double c_pt = cosine_sim(lf, lp);
            CHECK(d_pt < 0.08 && c_pt > 0.999);

            // Turn 2: warm bank_ready big-prefill (exercises async HostTierCpuExec + transient GPU scratch waves)
            std::vector<uint32_t> pf20_b(20);
            for (size_t i = 0; i < pf20_b.size(); ++i) pf20_b[i] = uint32_t(5 + (i * 11) % (MV - 5));
            std::vector<float> lf_w, lp_w;
            eng_full->spec_begin(pf20_b, 1, 2);
            CHECK(eng_full->first_logits(lf_w));
            (void)eng_full->spec_finish(nullptr);

            eng_part->spec_begin(pf20_b, 1, 2);
            CHECK(eng_part->first_logits(lp_w));
            (void)eng_part->spec_finish(nullptr);
            const double d_pw = max_abs_diff(lf_w, lp_w);
            const double c_pw = cosine_sim(lf_w, lp_w);
            CHECK(d_pw < 0.08 && c_pw > 0.999);

            // Post-warmup decode step() logits parity (numerically checks HostTierCpuExec decode output vs full-VRAM GPU)
            std::vector<float> df_st(static_cast<size_t>(MV));
            std::vector<float> dp_st(static_cast<size_t>(MV));
            double d_dec = 0.0, c_dec = 1.0;
            for (uint32_t t = 0; t < 4u; ++t) {
                const uint32_t tok = uint32_t(7u + t * 9u);
                (void)eng_full->step(tok, 20u + t, true, nullptr);
                (void)eng_part->step(tok, 20u + t, true, nullptr);
                CHECK(cudaMemcpy(df_st.data(), eng_full->logits(), size_t(MV) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaMemcpy(dp_st.data(), eng_part->logits(), size_t(MV) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                d_dec = std::max(d_dec, max_abs_diff(df_st, dp_st));
                c_dec = std::min(c_dec, cosine_sim(df_st, dp_st));
            }
            std::fprintf(stderr, "nemochonk-parity [mixed-quant-%s] partial-VRAM + 2-class HostTier/CPU: warm_pf cos=%.7f dec_step cos=%.7f (max_abs=%.6f) drafted=%llu\n",
                         tag, c_pw, c_dec, d_dec, (unsigned long long)stp[1]);
            CHECK(d_dec < 0.08 && c_dec > 0.999);

            // 4) 2-GPU in-process --split layer parity on mixed IQ4_NL + Q6_K(K6T) + IQ2_XXS/MXFP4
            int n_dev = 0;
            if (test_2gpu && cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev >= 2 && device_caps(1).mma_m16n8) {
                EngineOptions oip;
                oip.split_layers = true;
                oip.native_mtp = true;
                oip.fit = false;
                oip.split_at = {2};
                Model mip(p_mag.string(), "", 64, 1, oip);
                mip.set_ignore_eos(true);
                uint64_t stip[5] = {};
                const auto gip = mip.generate_spec(mu_ids, 6, 2, stip);
                CHECK(stip[1] == stm[1] && stip[2] == stm[2]);
                CHECK(gip == gb);
                std::fprintf(stderr, "nemochonk-parity [mixed-quant-%s] 2-GPU in-process --split layer: EXACT\n", tag);
            }
        }
#endif
    };
    run_mixed_quant_variant(GGML_IQ2_XXS, "iq2xxs", /*test_2gpu=*/true);
    run_mixed_quant_variant(GGML_IQ3_XXS, "iq3xxs", /*test_2gpu=*/false);
}

}  // namespace nemochonk_test
