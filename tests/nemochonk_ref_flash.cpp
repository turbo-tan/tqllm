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
    // vs full-bank (6/6 slots -> chunked prefill), including MTP KV-only fast path across 3 sub-chunks.
    {
        const uint32_t sw_len = 2100;
        const uint32_t sw_ctx = 2200;
        std::vector<uint32_t> long_ids(sw_len);
        for (uint32_t i = 0; i < sw_len; ++i) long_ids[i] = uint32_t(3 + (i % 50));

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
        std::fprintf(stderr, "nemochonk-parity [flash-super-window 2100t + MTP KV-only]: max_abs=%.6f cos=%.7f drafted=%llu/%llu acc=%llu/%llu\n",
                     d_sw, c_sw, (unsigned long long)st_sw[1], (unsigned long long)st_full[1],
                     (unsigned long long)st_sw[2], (unsigned long long)st_full[2]);
        CHECK(st_sw[1] > 0 && st_sw[1] == st_full[1] && st_sw[2] == st_full[2]);
        CHECK(d_sw < 0.05 && c_sw > 0.9999);
        CHECK(out_super == out_full);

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
}

}  // namespace nemochonk_test
