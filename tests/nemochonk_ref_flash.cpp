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
#include "device_free_cuda.hpp"
#include "engine.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "tp_comm.hpp"
#include "tqllm/model.hpp"
#include "x3_record.hpp"
#include <cuda_runtime.h>
#endif

#include <cstdio>
#include <filesystem>
#include <future>
#include <memory>
#include <set>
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
    // `[INST]` (pc_sys @ 300) / `[/INST]` (pc_anchor @ 1501) snapshot capture & prefix reuse.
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
        // Pageable H2D <= 64 KiB may return after staging before DMA finishes on stream 0; sync before non-blocking s().
        CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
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

            // 3b) n=128 multi-slab Int8Gemm (IQ4L + K6T) + super-window MMQ INT8 expert GEMM + --prefill-int8 off
            //     + multi-slab FP16 allow_i8=false down parity + heavy-RAM sw_nvme_wave_slots agreement.
            if (trunk_exp_type == GGML_IQ2_XXS) {
                auto eng_sw_ref = make_nemochonk_engine(gm, cfg_m, 320, {0, uint32_t(cfg_m.n_layer)}, {},
                                                        partial_budget, size_t(64) << 20, nullptr, 0,
                                                        /*enable_mtp=*/false, /*prompt_cache=*/true,
                                                        /*prefill_int8=*/0);
                auto * nc_ref = dynamic_cast<NemoChonkCuda *>(eng_sw_ref.get());
                CHECK(nc_ref != nullptr && !nc_ref->any_mmq_experts && !nc_ref->i8_gemm);

                const int i8_opt = tqllm_cuda::Int8Gemm::supported() ? 1 : -1;
                auto eng_sw_i8 = make_nemochonk_engine(gm, cfg_m, 320, {0, uint32_t(cfg_m.n_layer)}, {},
                                                       partial_budget, size_t(64) << 20, nullptr, 0,
                                                       /*enable_mtp=*/false, /*prompt_cache=*/true,
                                                       /*prefill_int8=*/i8_opt);
                auto * nc_i8 = dynamic_cast<NemoChonkCuda *>(eng_sw_i8.get());
                CHECK(nc_i8 != nullptr && nc_i8->any_mmq_experts);
                if (tqllm_cuda::Int8Gemm::supported()) {
                    CHECK(nc_i8->i8_gemm != nullptr && nc_i8->i8_dq_slab != nullptr);
                    // Force multi-slab dequant_rows_h -> int8_quant_rows (256/512/1024 rows across 64-row slabs).
                    nc_i8->i8_dq_slab_elems = std::min(nc_i8->i8_dq_slab_elems, size_t(64) * size_t(MD));
                }
                std::vector<uint32_t> pf128(128);
                for (size_t i = 0; i < pf128.size(); ++i) pf128[i] = uint32_t(3 + (i * 13) % (MV - 3));
                std::vector<float> l_fp16(static_cast<size_t>(MV)), l_sw(static_cast<size_t>(MV));
                (void)nc_ref->prefill_super_window(pf128.data(), 0, int(pf128.size()),
                                                   /*do_sample=*/true, /*need_logits_on_rank0=*/true,
                                                   /*client=*/true, /*ingest_mtp=*/false, uint32_t(pf128.size()));
                CHECK(cudaMemcpy(l_fp16.data(), nc_ref->scores, size_t(MV) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

                (void)nc_i8->prefill_super_window(pf128.data(), 0, int(pf128.size()),
                                                  /*do_sample=*/true, /*need_logits_on_rank0=*/true,
                                                  /*client=*/true, /*ingest_mtp=*/false, uint32_t(pf128.size()));
                CHECK(cudaMemcpy(l_sw.data(), nc_i8->scores, size_t(MV) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                const double d_sw_i8 = max_abs_diff(l_fp16, l_sw);
                const double c_sw_i8 = cosine_sim(l_fp16, l_sw);
                std::fprintf(stderr, "nemochonk-parity [mixed-quant-iq2xxs 128t multi-slab Int8 + SW-MMQ]: max_abs=%.6f cos=%.7f\n",
                             d_sw_i8, c_sw_i8);
                CHECK(d_sw_i8 < 0.12 && c_sw_i8 > 0.998);

                // Exercise multi-slab FP16 allow_i8=false down projection aliasing i8_gemm->w8() (n=288 > K6T fused_gemm_cols 256).
                if (nc_i8->i8_gemm && nc_i8->local.size() > 1 && nc_i8->local[1].shared_down.p) {
                    const Mat & dn_m = nc_i8->local[1].shared_down;
                    const int n_dn = 288;
                    std::vector<float> hx(size_t(n_dn) * size_t(dn_m.cols));
                    for (size_t i = 0; i < hx.size(); ++i) hx[i] = float(int((i * 37u) % 200u) - 100) * 0.01f;
                    CHECK(cudaMemcpyAsync(nc_ref->ffn_hid_buf, hx.data(), hx.size() * sizeof(float),
                                          cudaMemcpyHostToDevice, nc_ref->s()) == cudaSuccess);
                    CHECK(cudaMemcpyAsync(nc_i8->ffn_hid_buf, hx.data(), hx.size() * sizeof(float),
                                          cudaMemcpyHostToDevice, nc_i8->s()) == cudaSuccess);
                    const size_t saved_i8_w = nc_i8->i8_max_w;
                    nc_i8->i8_max_w = size_t(64) * size_t(dn_m.cols) * sizeof(__half);  // forces 4x 64-row FP16 slabs
                    nc_ref->project(nc_ref->local[1].shared_down, nc_ref->ffn_hid_buf, nullptr, nc_ref->shared_buf, n_dn, false);
                    nc_i8->project(dn_m, nc_i8->ffn_hid_buf, nullptr, nc_i8->shared_buf, n_dn, false);
                    nc_i8->i8_max_w = saved_i8_w;
                    nc_ref->synchronize();
                    nc_i8->synchronize();
                    std::vector<float> y_gemm(size_t(n_dn) * size_t(dn_m.rows));
                    std::vector<float> y_dq(size_t(n_dn) * size_t(dn_m.rows));
                    std::vector<float> y_slab(size_t(n_dn) * size_t(dn_m.rows));
                    CHECK(cudaMemcpy(y_gemm.data(), nc_ref->shared_buf, y_gemm.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(cudaMemcpy(y_slab.data(), nc_i8->shared_buf, y_slab.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                    // Also compare against whole-matrix dequant_h + cuBLAS on nc_ref.
                    __half * tmp_dq = nullptr;
                    const size_t dq_elems = size_t(dn_m.rows) * size_t(dn_m.cols);
                    CHECK(cudaMalloc(&tmp_dq, dq_elems * sizeof(__half)) == cudaSuccess);
                    __half * const saved_dq = nc_ref->dequant_half;
                    const size_t saved_dq_n = nc_ref->dequant_half_elems;
                    nc_ref->dequant_half = tmp_dq;
                    nc_ref->dequant_half_elems = dq_elems;
                    nc_ref->project(nc_ref->local[1].shared_down, nc_ref->ffn_hid_buf, nullptr, nc_ref->shared_buf, n_dn, false);
                    nc_ref->synchronize();
                    nc_ref->dequant_half = saved_dq;
                    nc_ref->dequant_half_elems = saved_dq_n;
                    CHECK(cudaFree(tmp_dq) == cudaSuccess);
                    CHECK(cudaMemcpy(y_dq.data(), nc_ref->shared_buf, y_dq.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                    const double d_dq = max_abs_diff(y_dq, y_slab);
                    const double d_gemm = max_abs_diff(y_gemm, y_slab);
                    const double c_gemm = cosine_sim(y_gemm, y_slab);
                    std::fprintf(stderr, "nemochonk-parity [mixed-quant-iq2xxs 288t K6T 4x64 FP16-slab]: vs_dq=%.7f vs_gemm=%.6f cos=%.7f\n",
                                 d_dq, d_gemm, c_gemm);
                    CHECK(d_dq < 1e-4 && d_gemm < 0.02 && c_gemm > 0.9999);
                }

                // Verify full-RAM heavy-offload super-window agreement on both single-chunk (64) and multi-chunk (128).
                if (auto * nc_p = dynamic_cast<NemoChonkCuda *>(eng_part.get());
                    nc_p && nc_p->host_tier && nc_p->host_tier_enabled_in_bank) {
                    const bool saved_pr = nc_p->host_tier_partial_ram;
                    const size_t saved_tot = nc_p->host_tier_total_experts_b;
                    const int saved_sw = nc_p->sw_transient_slots;
                    nc_p->host_tier_partial_ram = false;
                    nc_p->host_tier_total_experts_b = size_t(nc_p->current_vram_bank_bytes()) * 3u;
                    nc_p->sw_transient_slots = std::max(nc_p->sw_transient_slots, 4);
                    CHECK(nc_p->host_tier_heavy_ram() && nc_p->sw_nvme_wave_slots() >= 2);
                    CHECK(nc_p->prompt_wants_super_window(64));
                    CHECK(nc_p->choose_super_window(64) == 64);
                    CHECK(nc_p->prompt_wants_super_window(128) == (nc_p->choose_super_window(128) > 0));
                    nc_p->host_tier_partial_ram = saved_pr;
                    nc_p->host_tier_total_experts_b = saved_tot;
                    nc_p->sw_transient_slots = saved_sw;
                }
            }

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

    // ---- Native HF EXL3 (MistralLarge5ForCausalLM) + v_hr_order/beta_hr_order + sidecar MXFP4 MTP GGUF ----
    // mixed: every expert and matrix picks its own trellis width (1.0 to 2.5 bpw), so the banks use padded slots.
    auto run_nemochonk_exl3_ref_tests = [&](bool mixed) {
        std::fprintf(stderr, "nemochonk-parity: EXL3 suite with %s experts\n", mixed ? "mixed-width (1.0-2.5 bpw)" : "uniform 3.0 bpw");
        namespace fs = std::filesystem;
        Rng xrng;
        xrng.state = 0x13579BDF2468ACE0ull;

        const fs::path exl3_dir = dir / "nemochonk_exl3_hf";
        fs::remove_all(exl3_dir);
        fs::create_directories(exl3_dir);

        // 128-aligned Flash-like EXL3 dimensions:
        // pattern = "M-M*E" (3 blocks: blk.0 GDP+Dense, blk.1 GDP, blk.2 DSA+MoE)
        // gdp_dk = 128 (EXL3 128-block row reorder), gdp_dv = 64 (non-128 -> v_hr_order = true + 128x64 kernel).
        // Fd = 768 ensures quant_fuse_max_rows = 768 >= 768 so DSA QKV (split_3_f32) fuses AND ffn_down (256x768)
        // exercises 2x 128-row FP16 slabs via X3Format::dequant_rows_h.
        constexpr int D = 256, V = 128, S = 3;
        constexpr int nh = 4, hd = 128, ih = 2, id = 64, topk = 8;
        constexpr int gh = 2, gdk = 128, gdv = 64, gr = 3, ck = 4;
        constexpr int Fd = 768, L = 128, Fe = 256, E = 8, K = 2;

        auto write_exl3_config = [](const fs::path & dst, const char * pattern, int fd, int l_dim, int fe, int n_e, int n_h) {
            std::ofstream out(dst / "config.json");
            CHECK(out.good());
            out << "{\n"
                << "  \"architectures\": [\"MistralLarge5ForCausalLM\"],\n"
                << "  \"hidden_size\": " << D << ",\n"
                << "  \"vocab_size\": " << V << ",\n"
                << "  \"rms_norm_eps\": 1e-05,\n"
                << "  \"max_position_embeddings\": 256,\n"
                << "  \"hybrid_layer_pattern\": \"" << pattern << "\",\n"
                << "  \"intermediate_size\": " << fd << ",\n"
                << "  \"activation_tanh_clamp_scale\": 16.0,\n"
                << "  \"num_attention_heads\": " << n_h << ",\n"
                << "  \"num_key_value_heads\": 1,\n"
                << "  \"head_dim\": " << hd << ",\n"
                << "  \"index_topk\": " << topk << ",\n"
                << "  \"index_n_heads\": " << ih << ",\n"
                << "  \"index_head_dim\": " << id << ",\n"
                << "  \"indexer_norm_eps\": 1e-06,\n"
                << "  \"linear_num_key_heads\": " << gh << ",\n"
                << "  \"linear_num_value_heads\": " << gh << ",\n"
                << "  \"linear_key_head_dim\": " << gdk << ",\n"
                << "  \"linear_value_head_dim\": " << gdv << ",\n"
                << "  \"linear_conv_kernel_dim\": " << ck << ",\n"
                << "  \"linear_num_householder\": " << gr << ",\n"
                << "  \"linear_decay_lower_bound\": -20.0,\n"
                << "  \"n_routed_experts\": " << n_e << ",\n"
                << "  \"num_experts_per_tok\": " << K << ",\n"
                << "  \"moe_intermediate_size\": " << fe << ",\n"
                << "  \"moe_latent_size\": " << l_dim << ",\n"
                << "  \"n_shared_experts\": 1,\n"
                << "  \"routed_scaling_factor\": 3.16,\n"
                << "  \"router_bias_space\": \"logit\",\n"
                << "  \"num_residual_streams\": " << S << ",\n"
                << "  \"wide_residual_max_forget\": 0.1\n"
                << "}\n";
            CHECK(out.good());
        };
        write_exl3_config(exl3_dir, "M-M*E", Fd, L, Fe, E, nh);

        SafeWriter sw;
        auto add_bf16 = [&](SafeWriter & w, const std::string & name, std::vector<uint64_t> shape,
                            float scale = 0.2f, float bias = 0.0f) {
            uint64_t ne = 1;
            for (uint64_t d : shape) ne *= d;
            auto v = xrng.vec(size_t(ne), scale);
            for (float & x : v) x += bias;
            w.add(name, "BF16", std::move(shape), to_bf16_bytes(v));
        };
        auto add_f16 = [&](SafeWriter & w, const std::string & name, std::vector<uint64_t> shape, float scale = 0.15f) {
            uint64_t ne = 1;
            for (uint64_t d : shape) ne *= d;
            w.add(name, "F16", std::move(shape), to_f16_bytes(xrng.vec(size_t(ne), scale)));
        };
        auto add_f32 = [&](SafeWriter & w, const std::string & name, std::vector<uint64_t> shape,
                           float scale = 0.1f, float bias = 0.0f) {
            uint64_t ne = 1;
            for (uint64_t d : shape) ne *= d;
            auto v = xrng.vec(size_t(ne), scale);
            for (float & x : v) x += bias;
            w.add(name, "F32", std::move(shape), to_f32_bytes(v));
        };
        auto add_x3 = [&](SafeWriter & w, const std::string & mod, int rows, int cols, int kh, float sc_mag = 0.06f) {
            CHECK((rows % 128) == 0 && (cols % 128) == 0);
            const uint64_t words = uint64_t(8 * kh);
            const size_t n_u16 = size_t(cols / 16) * size_t(rows / 16) * size_t(words);
            std::vector<char> tr(n_u16 * 2u);
            for (size_t i = 0; i < n_u16; ++i) {
                const uint16_t v = uint16_t(xrng.next_u32() >> 16);
                std::memcpy(tr.data() + 2u * i, &v, 2u);
            }
            std::vector<float> su(static_cast<size_t>(cols)), sv(static_cast<size_t>(rows));
            for (float & x : su) x = sc_mag + std::fabs(xrng.uniform(sc_mag * 0.5f));
            for (float & x : sv) x = sc_mag + std::fabs(xrng.uniform(sc_mag * 0.5f));
            w.add(mod + ".trellis", "I16", {uint64_t(cols / 16), uint64_t(rows / 16), words}, std::move(tr));
            w.add(mod + ".suh", "F16", {uint64_t(cols)}, to_f16_bytes(su));
            w.add(mod + ".svh", "F16", {uint64_t(rows)}, to_f16_bytes(sv));
            w.add(mod + ".mul1", "I32", {}, std::vector<char>{'\x2d', '\xd1', '\xdc', '\x83'});
        };
        auto add_hc_hf = [&](SafeWriter & w, const std::string & p) {
            add_f32(w, p + ".reader.read_logit", {uint64_t(S)}, 0.1f, 0.0f);
            add_f32(w, p + ".writer.write_logit", {uint64_t(S)}, 0.1f, 0.0f);
            add_f32(w, p + ".writer.discount.retention_logit", {uint64_t(S)}, 0.1f, 2.0f);
        };
        auto add_gdp_hf = [&](SafeWriter & w, int ml) {
            const std::string sm = "layers." + std::to_string(ml) + ".";
            add_bf16(w, sm + "attention_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
            add_hc_hf(w, sm + "attention_connection");
            add_x3(w, sm + "attention.wq", gh * gdk, D, /*kh=*/10);
            add_x3(w, sm + "attention.wk", gh * gr * gdk, D, /*kh=*/10);
            add_x3(w, sm + "attention.wv", gh * gr * gdv, D, /*kh=*/10);
            add_x3(w, sm + "attention.wo_gate", gh * gdv, D, /*kh=*/10);
            add_x3(w, sm + "attention.wo", D, gh * gdv, /*kh=*/10);
            add_f16(w, sm + "attention.w_decay.weight", {uint64_t(gh), uint64_t(D)});
            add_f16(w, sm + "attention.w_beta.weight", {uint64_t(gh * gr), uint64_t(D)});
            add_f32(w, sm + "attention.decay.A_log", {uint64_t(gh)}, 0.2f, 0.3f);
            add_f32(w, sm + "attention.decay.dt_bias", {uint64_t(gh)}, 0.3f, 0.5f);
            add_bf16(w, sm + "attention.o_norm.weight", {uint64_t(gh * gdv)}, 0.05f, 1.0f);
            add_f32(w, sm + "attention.q_conv1d.weight", {uint64_t(gh * gdk), uint64_t(ck)}, 0.2f);
            add_f32(w, sm + "attention.k_conv1d.weight", {uint64_t(gh * gr * gdk), uint64_t(ck)}, 0.2f);
            add_f32(w, sm + "attention.v_conv1d.weight", {uint64_t(gh * gr * gdv), uint64_t(ck)}, 0.2f);
        };
        auto add_dsa_moe_hf = [&](SafeWriter & w, int ml, int n_h, int l_dim, int fe, int n_e) {
            const std::string sm = "layers." + std::to_string(ml) + ".";
            add_bf16(w, sm + "attention_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
            add_hc_hf(w, sm + "attention_connection");
            add_x3(w, sm + "attention.wq", n_h * hd, D, /*kh=*/10);
            add_x3(w, sm + "attention.wk", hd, D, /*kh=*/10);
            add_x3(w, sm + "attention.wv", hd, D, /*kh=*/10);
            add_x3(w, sm + "attention.wo", D, n_h * hd, /*kh=*/10);
            add_bf16(w, sm + "attention.indexer.q_input_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
            add_bf16(w, sm + "attention.indexer.q_input_norm.bias", {uint64_t(D)}, 0.05f);
            add_bf16(w, sm + "attention.indexer.k_norm.weight", {uint64_t(id)}, 0.05f, 1.0f);
            add_bf16(w, sm + "attention.indexer.k_norm.bias", {uint64_t(id)}, 0.05f);
            add_x3(w, sm + "attention.indexer.wq_b", ih * id, D, /*kh=*/12);
            add_f16(w, sm + "attention.indexer.wk.weight", {uint64_t(id), uint64_t(D)});
            add_f16(w, sm + "attention.indexer.weights_proj.weight", {uint64_t(ih), uint64_t(D)});

            add_bf16(w, sm + "ffn_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
            add_hc_hf(w, sm + "ffn_connection");
            add_f32(w, sm + "shortcut_moe_reader.read_logit", {uint64_t(S)}, 0.1f, 0.0f);
            add_bf16(w, sm + "shortcut_moe_pre_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
            add_f16(w, sm + "gate.weight", {uint64_t(n_e), uint64_t(D)});
            add_f32(w, sm + "router_biases", {uint64_t(n_e)}, 0.5f);
            add_x3(w, sm + "routed_expert_down_proj", l_dim, D, /*kh=*/10);
            add_x3(w, sm + "routed_expert_up_proj", D, l_dim, /*kh=*/10);
            add_bf16(w, sm + "routed_expert_norm.weight", {uint64_t(l_dim)}, 0.05f, 1.0f);
            add_x3(w, sm + "shared_experts.w1", fe, D, /*kh=*/10);
            add_x3(w, sm + "shared_experts.w2", D, fe, /*kh=*/10);
            for (int e = 0; e < n_e; ++e) {
                const std::string ep = sm + "experts." + std::to_string(e) + ".";
                add_x3(w, ep + "w1", fe, l_dim, /*kh=*/mixed ? 2 + e % 4 : 6, 0.07f);
                add_x3(w, ep + "w2", l_dim, fe, /*kh=*/mixed ? 2 + (e * 3 + e / 4 + 1) % 4 : 6, 0.07f);
            }
        };

        add_bf16(sw, "tok_embeddings.weight", {uint64_t(V), uint64_t(D)}, 0.25f);
        add_bf16(sw, "norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
        add_x3(sw, "output", V, D, /*kh=*/12, 0.08f);  // 6.0 bpw LM head
        add_f32(sw, "wide_residual_readout.read_logit", {uint64_t(S)}, 0.1f, 0.0f);
        for (int ml : {0, 2}) add_gdp_hf(sw, ml);
        {
            const std::string sf = "layers.1.";
            add_bf16(sw, sf + "ffn_norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
            add_hc_hf(sw, sf + "ffn_connection");
            add_x3(sw, sf + "ffn.ffn.w1", Fd, D, /*kh=*/10);
            add_x3(sw, sf + "ffn.ffn.w2", D, Fd, /*kh=*/10);
        }
        add_dsa_moe_hf(sw, 3, nh, L, Fe, E);
        sw.write(exl3_dir / "model.safetensors");

        // Incomplete tokenizer pair (tokenizer.json without tokenizer_config.json) must not break token-ID loading.
        {
            std::ofstream dummy_tok(exl3_dir / "tokenizer.json");
            dummy_tok << "{}\n";
            dummy_tok.close();
            GgufFile g_notok = gguf_open(exl3_dir.string());
            CHECK(!g_notok.has("tokenizer.ggml.tokens"));
            fs::remove(exl3_dir / "tokenizer.json");
        }

        // 1) Auto-discovery: 0 sidecars -> empty string.
        CHECK(nemochonk_discover_mtp_sidecar(exl3_dir.string()).empty());

        // Write sibling MXFP4 MTP sidecar GGUF (configurable block index, dims, optional missing norm / MXFP4 dense).
        auto write_mtp_sidecar = [&](const fs::path & path, int blk_idx, int hidden_dim, int n_h,
                                     int l_dim, int fe, int n_e,
                                     bool omit_final_norm = false, bool mxfp4_latent_down = false) {
            GgufWriter mg;
            mg.kv_str("general.architecture", "nemochonk");
            mg.kv_u32("nemochonk.block_count", uint32_t(blk_idx + 1));
            mg.kv_u32("nemochonk.nextn_predict_layers", 1);
            mg.kv_u32("nemochonk.embedding_length", uint32_t(hidden_dim));
            mg.kv_u32("nemochonk.vocab_size", uint32_t(V));
            mg.kv_u32("nemochonk.attention.head_count", uint32_t(n_h));
            mg.kv_u32("nemochonk.attention.key_length", uint32_t(hd));
            mg.kv_u32("nemochonk.attention.value_length", uint32_t(hd));
            mg.kv_u32("nemochonk.attention.indexer.head_count", uint32_t(ih));
            mg.kv_u32("nemochonk.attention.indexer.key_length", uint32_t(id));
            mg.kv_u32("nemochonk.attention.indexer.top_k", uint32_t(topk));
            mg.kv_u32("nemochonk.expert_count", uint32_t(n_e));
            mg.kv_u32("nemochonk.expert_used_count", uint32_t(K));
            mg.kv_u32("nemochonk.expert_shared_count", 1);
            mg.kv_u32("nemochonk.moe_latent_size", uint32_t(l_dim));
            auto m_bf16 = [&](const std::string & name, int rows, int cols, float sc = 0.15f, float bias = 0.0f) {
                auto v = xrng.vec(size_t(rows) * size_t(cols), sc);
                for (float & x : v) x += bias;
                if (cols == 1) mg.add_tensor(name, GGML_BF16, {uint64_t(rows)}, to_bf16_bytes(v));
                else mg.add_tensor(name, GGML_BF16, {uint64_t(cols), uint64_t(rows)}, to_bf16_bytes(v));
            };
            const std::string p = "blk." + std::to_string(blk_idx) + ".";
            m_bf16(p + "nextn.enorm.weight", hidden_dim, 1, 0.05f, 1.0f);
            m_bf16(p + "nextn.hnorm.weight", hidden_dim, 1, 0.05f, 1.0f);
            m_bf16(p + "nextn.eh_proj.weight", hidden_dim, 2 * hidden_dim, 0.1f);
            if (!omit_final_norm) m_bf16(p + "nextn.shared_head_norm.weight", hidden_dim, 1, 0.05f, 1.0f);
            m_bf16(p + "attn_norm.weight", hidden_dim, 1, 0.05f, 1.0f);
            m_bf16(p + "attn_q.weight", n_h * hd, hidden_dim);
            m_bf16(p + "attn_k.weight", hd, hidden_dim);
            m_bf16(p + "attn_v.weight", hd, hidden_dim);
            m_bf16(p + "attn_output.weight", hidden_dim, n_h * hd);
            m_bf16(p + "indexer.q_norm.weight", hidden_dim, 1, 0.05f, 1.0f);
            m_bf16(p + "indexer.q_norm.bias", hidden_dim, 1, 0.05f);
            m_bf16(p + "indexer.k_norm.weight", id, 1, 0.05f, 1.0f);
            m_bf16(p + "indexer.k_norm.bias", id, 1, 0.05f);
            m_bf16(p + "indexer.attn_q_b.weight", ih * id, hidden_dim);
            m_bf16(p + "indexer.attn_k.weight", id, hidden_dim);
            m_bf16(p + "indexer.proj.weight", ih, hidden_dim);
            m_bf16(p + "ffn_norm.weight", hidden_dim, 1, 0.05f, 1.0f);
            m_bf16(p + "ffn_gate_inp.weight", n_e, hidden_dim);
            mg.add_tensor(p + "exp_probs_b.bias", GGML_F32, {uint64_t(n_e)}, to_f32_bytes(xrng.vec(n_e, 0.4f)));
            if (mxfp4_latent_down) {
                const auto q = quantize_mxfp4_both(xrng.vec(size_t(l_dim) * size_t(hidden_dim), 0.15f), l_dim, hidden_dim);
                mg.add_tensor(p + "ffn_latent_down.weight", GGML_MXFP4, {uint64_t(hidden_dim), uint64_t(l_dim)}, q.ggml_bytes);
            } else {
                m_bf16(p + "ffn_latent_down.weight", l_dim, hidden_dim);
            }
            m_bf16(p + "ffn_latent_up.weight", hidden_dim, l_dim);
            m_bf16(p + "ffn_routed_norm.weight", l_dim, 1, 0.05f, 1.0f);
            m_bf16(p + "ffn_up_shexp.weight", fe, hidden_dim);
            m_bf16(p + "ffn_down_shexp.weight", hidden_dim, fe);
            std::vector<char> up_all, dn_all;
            for (int e = 0; e < n_e; ++e) {
                const auto q1 = quantize_mxfp4_both(xrng.vec(size_t(fe) * size_t(l_dim), 0.15f), fe, l_dim);
                const auto q2 = quantize_mxfp4_both(xrng.vec(size_t(l_dim) * size_t(fe), 0.15f), l_dim, fe);
                up_all.insert(up_all.end(), q1.ggml_bytes.begin(), q1.ggml_bytes.end());
                dn_all.insert(dn_all.end(), q2.ggml_bytes.begin(), q2.ggml_bytes.end());
            }
            mg.add_tensor(p + "ffn_up_exps.weight", GGML_MXFP4, {uint64_t(l_dim), uint64_t(fe), uint64_t(n_e)}, up_all);
            mg.add_tensor(p + "ffn_down_exps.weight", GGML_MXFP4, {uint64_t(fe), uint64_t(l_dim), uint64_t(n_e)}, dn_all);
            mg.write(path);
        };

        const fs::path mtp_sidecar = exl3_dir / "NemoChonk-Test-MTP.gguf";
        write_mtp_sidecar(mtp_sidecar, 3, D, nh, L, Fe, E);
        CHECK(nemochonk_discover_mtp_sidecar(exl3_dir.string()) == mtp_sidecar.string());

        // Ambiguous >1 sidecar must throw cleanly.
        const fs::path dup_sidecar = exl3_dir / "mtp.gguf";
        write_mtp_sidecar(dup_sidecar, 3, D, nh, L, Fe, E);
        {
            bool threw = false;
            try { (void)nemochonk_discover_mtp_sidecar(exl3_dir.string()); } catch (const std::runtime_error &) { threw = true; }
            CHECK(threw);
        }
        fs::remove(dup_sidecar);

        // Open HF EXL3 folder, verify metadata + read_slice_body + error guards + valid overlay.
        GgufFile gx = gguf_open(exl3_dir.string());
        const NemoChonkConfig cfg_base = nemochonk_parse_config(gx);
        nemochonk_validate_schema(gx, cfg_base);
        CHECK(cfg_base.gdp_v_hr_order && !cfg_base.gdp_beta_hr_order && !cfg_base.has_mtp);
        CHECK(bool(gx.tensors.at("blk.2.ffn_up_exps.weight").read_slice_body));
        CHECK(bool(gx.tensors.at("blk.2.ffn_down_exps.weight").read_slice_body));
        for (const char * n : {"blk.2.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight"}) {
            const auto & t = gx.tensors.at(n);
            CHECK((t.slot_bytes != 0) == mixed && t.uniform_slices == !mixed);
            if (!mixed) continue;
            CHECK(t.slice_layouts && std::set<uint8_t>(t.slice_layouts->begin(), t.slice_layouts->end()).size() == 4u);
            CHECK(t.slot_bytes * uint64_t(E) > t.bytes);  // the slots are padded, `bytes` is what the folder stores
        }
        auto expert_slot_b = [](const GgufFile & g, const std::string & blk, int n_e) {
            size_t b = 0;
            for (const char * n : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                const auto & t = g.tensors.at(blk + n);
                b += size_t(t.slot_bytes ? t.slot_bytes : t.bytes / uint64_t(n_e));
            }
            return b;
        };

        const fs::path bad_mtp = dir / "nemochonk_bad_mtp.gguf";
        write_mtp_sidecar(bad_mtp, 3, D + 64, nh, L, Fe, E);
        {
            GgufFile gx_bad = gx;
            bool threw = false;
            try { nemochonk_overlay_mtp_gguf(gx_bad, bad_mtp.string()); } catch (const std::runtime_error &) { threw = true; }
            CHECK(threw);
        }

        nemochonk_overlay_mtp_gguf(gx, mtp_sidecar.string());
        const NemoChonkConfig cfg_x = nemochonk_parse_config(gx);
        nemochonk_validate_schema(gx, cfg_x);
        CHECK(cfg_x.has_mtp && cfg_x.mtp_blk_layout && cfg_x.n_layer == 3 && cfg_x.gdp_v_hr_order);

        // Exception safety on failed override: original embedded MTP must remain intact!
        const fs::path incomplete_mtp = dir / "nemochonk_incomplete_mtp.gguf";
        write_mtp_sidecar(incomplete_mtp, 3, D, nh, L, Fe, E, /*omit_final_norm=*/true);
        {
            GgufFile gx_safe = gx;
            const size_t n_tensors_before = gx_safe.tensors.size();
            const double blk_cnt_before = gx_safe.num("nemochonk.block_count");
            bool threw = false;
            try { nemochonk_overlay_mtp_gguf(gx_safe, incomplete_mtp.string()); } catch (const std::runtime_error &) { threw = true; }
            CHECK(threw);
            CHECK(gx_safe.tensors.size() == n_tensors_before && gx_safe.num("nemochonk.block_count") == blk_cnt_before);
            nemochonk_validate_schema(gx_safe, nemochonk_parse_config(gx_safe));
        }

        // Physical GGUF X3 expert tensor (without make_slice) must be rejected at schema validation.
        {
            GgufFile gx_phys = gx;
            gx_phys.tensors.at("blk.3.ffn_up_exps.weight").type = GGML_X3;
            gx_phys.tensors.at("blk.3.ffn_up_exps.weight").make_slice = nullptr;
            bool threw = false;
            try { nemochonk_validate_schema(gx_phys, cfg_x); } catch (const std::runtime_error &) { threw = true; }
            CHECK(threw);
        }

        // Maya dialect must reject v_hr_order / beta_hr_order flags.
        {
            GgufFile g_maya;
            g_maya.kv["general.architecture"].str = "nemochonk";
            g_maya.kv["nemochonk.block_count"].num = 1.0;
            g_maya.kv["nemochonk.ssm.v_hr_order"].num = 1.0;
            g_maya.tensors["layers.0.attention_norm.weight"] = {};
            bool threw = false;
            try { (void)nemochonk_parse_config(g_maya); } catch (const std::runtime_error &) { threw = true; }
            CHECK(threw);
        }

        // Valid override of an already-embedded MTP head (also builds mixed MXFP4-dense + EXL3 fixture for P1 #1).
        const fs::path mtp_mix_mxfp4 = dir / "nemochonk_mix_mxfp4_mtp.gguf";
        write_mtp_sidecar(mtp_mix_mxfp4, 3, D, nh, L, Fe, E, /*omit_final_norm=*/false, /*mxfp4_latent_down=*/true);
        GgufFile gx_mix = gx;
        nemochonk_overlay_mtp_gguf(gx_mix, mtp_mix_mxfp4.string());
        const NemoChonkConfig cfg_mix = nemochonk_parse_config(gx_mix);
        nemochonk_validate_schema(gx_mix, cfg_mix);
        CHECK(gx_mix.tensors.at("blk.3.ffn_latent_down.weight").type == GGML_MXFP4);

        // CPU reference forward on EXL3 HF folder (tests x3_dequant_records_f32 + v_hr_order + beta_hr_order!).
        NemoChonkCpuRef cpu_x(gx, cfg_x);
        std::vector<int32_t> x_ids{3, 7, 15, 23, 31, 41};
        const auto ref_seq = cpu_x.forward_sequence(x_ids);
        CHECK(ref_seq.size() == x_ids.size() * size_t(V));
        std::vector<float> ref_last(ref_seq.end() - ptrdiff_t(V), ref_seq.end());
        for (float v : ref_last) CHECK(std::isfinite(v));

        GgufFile gx_beta = gx;
        gx_beta.kv["nemochonk.ssm.beta_hr_order"].num = 1.0;
        const NemoChonkConfig cfg_beta = nemochonk_parse_config(gx_beta);
        CHECK(cfg_beta.gdp_v_hr_order && cfg_beta.gdp_beta_hr_order);
        NemoChonkCpuRef cpu_beta(gx_beta, cfg_beta);
        const auto ref_beta_seq = cpu_beta.forward_sequence(x_ids);
        std::vector<float> ref_beta_last(ref_beta_seq.end() - ptrdiff_t(V), ref_beta_seq.end());
        for (float v : ref_beta_last) CHECK(std::isfinite(v));
        std::fprintf(stderr, "nemochonk-ref [EXL3 HF + v_hr_order/beta_hr_order + sidecar MTP]: CPU ref OK\n");

#ifdef NEMOCHONK_TEST_CUDA
        auto check_logits_parity = [&](const char * tag, const std::vector<float> & ref,
                                       const std::vector<float> & got, double max_tol, double cos_tol) {
            const double d = max_abs_diff(ref, got);
            const double c = cosine_sim(ref, got);
            const int ar = int(std::max_element(ref.begin(), ref.end()) - ref.begin());
            const int ag = int(std::max_element(got.begin(), got.end()) - got.begin());
            std::fprintf(stderr, "nemochonk-parity %s: max_abs=%.6f cos=%.7f argmax=%d/%d logits=%016llx\n", tag, d, c, ag,
                         ar, (unsigned long long)fnv1a(got.data(), got.size() * sizeof(float)));
            CHECK(d < max_tol && c > cos_tol && ag == ar);
        };

        // CLI factory modes: auto sidecar, --no-mtp, explicit -md, -md + --no-mtp rejection, and --prefill-int8 off.
        {
            std::vector<uint32_t> u_ids(x_ids.begin(), x_ids.end());
            EngineOptions o_auto, o_nomtp, o_md, o_bad;
            o_auto.fit = false; o_auto.fit_target_mb = 64;
            o_nomtp.fit = false; o_nomtp.fit_target_mb = 64; o_nomtp.no_mtp = true;
            o_md.fit = false; o_md.fit_target_mb = 64; o_md.draft_model = mtp_sidecar.string();
            o_bad.fit = false; o_bad.fit_target_mb = 64; o_bad.draft_model = mtp_sidecar.string(); o_bad.no_mtp = true;

            bool threw_bad = false;
            try { Model m_bad(exl3_dir.string(), "", 128, 1, o_bad); } catch (const std::invalid_argument &) { threw_bad = true; }
            CHECK(threw_bad);

            Model m_nomtp(exl3_dir.string(), "", 128, 1, o_nomtp);
            Model m_auto(exl3_dir.string(), "", 128, 1, o_auto);
            Model m_md(exl3_dir.string(), "", 128, 1, o_md);
            CHECK(!m_nomtp.native_mtp() && m_auto.native_mtp() && m_md.native_mtp());
            m_nomtp.set_ignore_eos(true);
            m_auto.set_ignore_eos(true);
            m_md.set_ignore_eos(true);

            const auto g_nomtp = m_nomtp.generate_spec(u_ids, 6, -1, nullptr);
            uint64_t st_auto[5] = {}, st_md[5] = {};
            const auto g_auto = m_auto.generate_spec(u_ids, 6, 3, st_auto);
            const auto g_md = m_md.generate_spec(u_ids, 6, 3, st_md);
            CHECK(st_auto[1] > 0 && st_md[1] > 0);
            CHECK(g_auto == g_nomtp && g_md == g_nomtp);

            EngineOptions o_no_i8 = o_auto;
            o_no_i8.prefill_int8 = 0;
            Model m_no_i8(exl3_dir.string(), "", 128, 1, o_no_i8);
            m_no_i8.set_ignore_eos(true);
            CHECK(m_no_i8.generate_spec(u_ids, 6, 3, nullptr) == g_nomtp);
            std::fprintf(stderr, "nemochonk-parity [EXL3 HF + sidecar MTP] auto/-md/--no-mtp/--prefill-int8 off greedy: EXACT (drafted=%llu)\n",
                         (unsigned long long)st_auto[1]);
        }

        // CPU-ref vs CUDA parity: fusion assertions, Int8Gemm + 2-slab FP16 down, beta_hr_order, and P1 #1 mixed scratch.
        {
            auto eng_full = make_nemochonk_engine(gx, cfg_x, 128, {0, uint32_t(cfg_x.n_layer)}, {},
                                                  size_t(64) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
            eng_full->set_ignore_eos(true);
            const auto * nc_full = dynamic_cast<const NemoChonkCuda *>(eng_full.get());
            CHECK(nc_full != nullptr);
            CHECK(nc_full->local[0].gdp_vg_fused.p != nullptr);
            CHECK(nc_full->local[2].dsa_qkv_fused.p != nullptr);
            CHECK(nc_full->local[2].dsa_idx_fused.p != nullptr);
            CHECK(nc_full->x3_dedup_groups_h != nullptr);
            if (tqllm_cuda::Int8Gemm::supported() && tqllm_cuda::Int8Gemm::default_on()) {
                // i8_max_w == D * Fd == 196608 => cap_rows = 128 < 256 => 2-slab FP16 dequant_rows_h on ffn_down!
                CHECK(nc_full->i8_gemm != nullptr && nc_full->i8_max_w == size_t(D) * size_t(Fd));
            }

            for (size_t t = 0; t < x_ids.size(); ++t) {
                (void)eng_full->step(uint32_t(x_ids[t]), uint32_t(t), t + 1 == x_ids.size(), nullptr);
            }
            std::vector<float> gpu_last(static_cast<size_t>(V));
            CHECK(cudaMemcpy(gpu_last.data(), eng_full->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            check_logits_parity("[EXL3 HF] CUDA vs CPU-ref", ref_last, gpu_last, 0.08, 0.999);

            // End-to-end beta_hr_order == true parity (CPU-ref vs CUDA step + MTP verify/commit rollback).
            {
                auto eng_beta = make_nemochonk_engine(gx_beta, cfg_beta, 128, {0, uint32_t(cfg_beta.n_layer)}, {},
                                                      size_t(64) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
                eng_beta->set_ignore_eos(true);
                for (size_t t = 0; t < x_ids.size(); ++t) {
                    (void)eng_beta->step(uint32_t(x_ids[t]), uint32_t(t), t + 1 == x_ids.size(), nullptr);
                }
                std::vector<float> gb_last(static_cast<size_t>(V));
                CHECK(cudaMemcpy(gb_last.data(), eng_beta->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                check_logits_parity("[EXL3 HF beta_hr_order] CUDA vs CPU-ref", ref_beta_last, gb_last, 0.08, 0.999);
                std::vector<uint32_t> u_ids(x_ids.begin(), x_ids.end());
                eng_beta->spec_begin(u_ids, 6, -1);
                while (eng_beta->spec_advance()) {}
                const auto g_plain = eng_beta->spec_finish(nullptr);
                eng_beta->spec_begin(u_ids, 6, 3);
                while (eng_beta->spec_advance()) {}
                const auto g_spec = eng_beta->spec_finish(nullptr);
                CHECK(g_spec == g_plain);
            }

            // Prefill n=20 and n=64 vs step-by-step parity (exercises Int8Gemm + 2-slab FP16 dequant_rows_h + split_2/3_f32).
            std::vector<uint32_t> pf64(64);
            for (size_t i = 0; i < pf64.size(); ++i) pf64[i] = uint32_t(3 + (i * 7) % (V - 3));
            std::vector<float> l_step(static_cast<size_t>(V)), l_pf64;
            for (size_t t = 0; t < pf64.size(); ++t) {
                (void)eng_full->step(pf64[t], uint32_t(t), t + 1 == pf64.size(), nullptr);
            }
            CHECK(cudaMemcpy(l_step.data(), eng_full->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            eng_full->spec_begin(pf64, 1, -1);
            CHECK(eng_full->first_logits(l_pf64));
            (void)eng_full->spec_finish(nullptr);
            check_logits_parity("[EXL3 HF] 64-tok prefill vs step", l_step, l_pf64, 0.12, 0.999);

            // --prefill-int8 off (prefill_int8=0) guard: disables Int8Gemm and falls back to exact FP16 dequant_h.
            {
                auto eng_fp16 = make_nemochonk_engine(gx, cfg_x, 128, {0, uint32_t(cfg_x.n_layer)}, {},
                                                      size_t(64) << 20, size_t(64) << 20, nullptr, 0,
                                                      /*enable_mtp=*/true, /*prompt_cache=*/true, /*prefill_int8=*/0);
                const auto * nc_fp16 = dynamic_cast<const NemoChonkCuda *>(eng_fp16.get());
                CHECK(nc_fp16 != nullptr && !nc_fp16->i8_gemm && nc_fp16->dequant_half != nullptr);
                std::vector<float> l_fp16;
                eng_fp16->spec_begin(pf64, 1, -1);
                CHECK(eng_fp16->first_logits(l_fp16));
                (void)eng_fp16->spec_finish(nullptr);
                check_logits_parity("[EXL3 HF --prefill-int8 off] 64-tok FP16 vs step", l_step, l_fp16, 0.08, 0.9995);
            }

            // P1 #1 regression: coexistence of i8_gemm (EXL3 trunk) + smaller dequant_half (MXFP4 dense in MTP)
            // at BOTH n=20 (<64) and n=64 (>=64, including allow_i8=false 2-slab FP16 ffn_down).
            {
                auto eng_mix = make_nemochonk_engine(gx_mix, cfg_mix, 128, {0, uint32_t(cfg_mix.n_layer)}, {},
                                                     size_t(64) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
                const auto * nc_mix = dynamic_cast<const NemoChonkCuda *>(eng_mix.get());
                CHECK(nc_mix != nullptr && nc_mix->dequant_half != nullptr);
                if (tqllm_cuda::Int8Gemm::supported() && tqllm_cuda::Int8Gemm::default_on()) {
                    CHECK(nc_mix->i8_gemm != nullptr && nc_mix->dequant_half_elems < nc_mix->i8_max_w);
                }
                std::vector<uint32_t> pf20(pf64.begin(), pf64.begin() + 20);
                std::vector<float> l_mix20, l_mix64, l_step20(static_cast<size_t>(V));
                for (size_t t = 0; t < pf20.size(); ++t) {
                    (void)eng_mix->step(pf20[t], uint32_t(t), t + 1 == pf20.size(), nullptr);
                }
                CHECK(cudaMemcpy(l_step20.data(), eng_mix->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                eng_mix->spec_begin(pf20, 1, -1);
                CHECK(eng_mix->first_logits(l_mix20));
                (void)eng_mix->spec_finish(nullptr);
                check_logits_parity("[EXL3+MXFP4 mixed scratch] 20-tok prefill vs step", l_step20, l_mix20, 0.08, 0.999);
                eng_mix->spec_begin(pf64, 1, -1);
                CHECK(eng_mix->first_logits(l_mix64));
                (void)eng_mix->spec_finish(nullptr);
                check_logits_parity("[EXL3+MXFP4 mixed scratch] 64-tok prefill vs step", l_step, l_mix64, 0.12, 0.999);
            }

            // Partial-VRAM bank (4/8 slots) + MTP verify/commit GDP v_hr_order rollback parity (no HostTier on tiny <1MiB slots).
            const size_t x3_slot_b = expert_slot_b(gx, "blk.2.", E), mx_slot_b = expert_slot_b(gx, "blk.3.", E);
            const size_t partial_b = (x3_slot_b + mx_slot_b) * 4u;
            auto eng_part = make_nemochonk_engine(gx, cfg_x, 128, {0, uint32_t(cfg_x.n_layer)}, {},
                                                  partial_b, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
            eng_part->set_ignore_eos(true);

            std::vector<uint32_t> pf20(pf64.begin(), pf64.begin() + 20);
            std::vector<float> lf, lp;
            eng_full->spec_begin(pf20, 8, 3);
            CHECK(eng_full->first_logits(lf));
            while (eng_full->spec_advance()) {}
            const auto gf_out = eng_full->spec_finish(nullptr);

            eng_part->spec_begin(pf20, 8, 3);
            CHECK(eng_part->first_logits(lp));
            while (eng_part->spec_advance()) {}
            uint64_t stp[5] = {};
            const auto gp_out = eng_part->spec_finish(stp);
            CHECK(gf_out.size() == 8u && gp_out.size() == 8u && stp[1] > 0);
            CHECK(max_abs_diff(lf, lp) < 0.08 && cosine_sim(lf, lp) > 0.999);
            CHECK(gp_out == gf_out);
            std::fprintf(stderr, "nemochonk-parity [EXL3 HF] partial-VRAM bank (4/8) + MTP verify: EXACT (drafted=%llu)\n",
                         (unsigned long long)stp[1]);

            if (mixed) {  // a draft (MTP) layer whose experts mix widths too: full and partial banks draft and accept alike
                GgufFile g_mtp = gx;
                for (const char * n : {"ffn_up_exps.weight", "ffn_down_exps.weight"})
                    g_mtp.tensors.at(std::string("blk.3.") + n) = gx.tensors.at(std::string("blk.2.") + n);
                std::vector<uint32_t> toks[2];
                uint64_t st[2][5] = {};
                for (int k = 0; k < 2; ++k) {
                    auto e = make_nemochonk_engine(g_mtp, cfg_x, 128, {0, uint32_t(cfg_x.n_layer)}, {},
                                                   k ? x3_slot_b * 8u : size_t(64) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
                    e->set_ignore_eos(true);
                    e->spec_begin(pf20, 8, 3);
                    while (e->spec_advance()) {}
                    toks[k] = e->spec_finish(st[k]);
                }
                CHECK(toks[0] == gf_out && toks[1] == gf_out && st[0][1] > 0 && st[0][1] == st[1][1] && st[0][2] == st[1][2]);
                std::fprintf(stderr, "nemochonk-parity [EXL3 HF] MTP layer with mixed-width experts: EXACT (drafted=%llu accepted=%llu)\n",
                             (unsigned long long)st[0][1], (unsigned long long)st[0][2]);
            }

            // #311 full-bank preload + CUDA decode/verify graph parity + bounded cache + flat VRAM + bank invalidation.
            {
                auto eng_graph = make_nemochonk_engine(gx, cfg_x, 128, {0, uint32_t(cfg_x.n_layer)}, {},
                                                       size_t(64) << 20, size_t(64) << 20, nullptr, 0,
                                                       /*enable_mtp=*/true);
                eng_graph->set_ignore_eos(true);
                nemochonk_fit_host_tier(*eng_graph);
                CHECK(!nemochonk_bank_full(*eng_graph, 2));  // fitting alone loads no experts: ranks do it one at a time
                nemochonk_preload_banks(*eng_graph);
                auto * nc_g0 = dynamic_cast<NemoChonkCuda *>(eng_graph.get());
                CHECK(nc_g0 != nullptr);
                CHECK(!nemochonk_bank_full(*eng_graph, 0));
                CHECK(nemochonk_bank_full(*eng_graph, 2));
                CHECK(!nemochonk_bank_full(*eng_graph, 3));
                CHECK(nc_g0->try_activate_full_bank(0) && nc_g0->try_activate_full_bank(1));
                CHECK(!nemochonk_bank_full(*eng_part, 2));
                CHECK(nemochonk_decode_graph_stats(*eng_part).replays == 0u);

                // Eager baseline (same full-resident setup with graphs explicitly disabled in-process for A/B).
                auto eng_eager = make_nemochonk_engine(gx, cfg_x, 128, {0, uint32_t(cfg_x.n_layer)}, {},
                                                       size_t(64) << 20, size_t(64) << 20, nullptr, 0,
                                                       /*enable_mtp=*/true);
                eng_eager->set_ignore_eos(true);
                nemochonk_fit_host_tier(*eng_eager);
                nemochonk_preload_banks(*eng_eager);
                auto * nc_eager = dynamic_cast<NemoChonkCuda *>(eng_eager.get());
                CHECK(nc_eager != nullptr);
                nc_eager->decode_graphs.disabled = true;

                std::vector<uint32_t> eager_toks, graph_toks;
                uint32_t pos_g = 0;
                for (uint32_t tok : pf20) {
                    (void)eng_eager->step(tok, pos_g, false, nullptr);
                    (void)eng_graph->step(tok, pos_g, false, nullptr);
                    ++pos_g;
                }
                // This process's own device bytes (NVML): free memory is device-wide, so other ctest jobs and, on
                // unified memory (GB10), the host's page cache move it. 0 where NVML has no per-process numbers.
                const size_t used_before = device_process_used_bytes();
                uint32_t cur_tok = pf20.back();
                for (int s = 0; s < 16; ++s) {
                    const uint32_t e_t = uint32_t(eng_eager->step(cur_tok, pos_g + uint32_t(s), true, nullptr));
                    const uint32_t g_t = uint32_t(eng_graph->step(cur_tok, pos_g + uint32_t(s), true, nullptr));
                    eager_toks.push_back(e_t);
                    graph_toks.push_back(g_t);
                    CHECK(e_t == g_t);
                    cur_tok = e_t;
                }
                const size_t used_after = device_process_used_bytes();
                const auto st_step = nemochonk_decode_graph_stats(*eng_graph);
                CHECK(st_step.captures >= 1u && st_step.replays > 0u);
                CHECK(st_step.live_execs > 0u && st_step.live_execs <= 8u);
                CHECK(used_after <= used_before + (size_t(8) << 20));  // graph replays allocate nothing
                CHECK(nemochonk_decode_graph_stats(*eng_eager).captures == 0u);

                // MTP speculative decode + verify graphs (`n = 2..4`) must match eager bit/token-identical.
                eng_eager->spec_begin(pf20, 12, 3);
                while (eng_eager->spec_advance()) {}
                const auto s_eager = eng_eager->spec_finish(nullptr);

                eng_graph->spec_begin(pf20, 12, 3);
                while (eng_graph->spec_advance()) {}
                const auto s_graph = eng_graph->spec_finish(nullptr);
                CHECK(s_graph == s_eager);
                const auto st_mtp = nemochonk_decode_graph_stats(*eng_graph);
                CHECK(st_mtp.live_execs > 0u && st_mtp.live_execs <= 8u);

                // Any bank lend / release must immediately invalidate all captured graphs; refill + replay stays exact.
                auto * nc_g = dynamic_cast<NemoChonkCuda *>(eng_graph.get());
                CHECK(nc_g != nullptr && nc_g->bank != nullptr);
                // the target in the engine's own free measure (device_free_bytes: unified memory corrected), else on
                // GB10 raw cudaMemGetInfo sits below what the engine counts as free and nothing is lent
                const int lent = nc_g->lend_device_memory(device_free_bytes() + (size_t(64) << 20));
                CHECK(lent > 0);
                const auto st_inv = nemochonk_decode_graph_stats(*eng_graph);
                CHECK(st_inv.live_execs == 0u && st_inv.invalidations > 0u);

                nc_g->return_device_memory();
                nemochonk_fit_host_tier(*eng_graph);
                nemochonk_preload_banks(*eng_graph);
                eng_graph->spec_begin(pf20, 12, 3);
                while (eng_graph->spec_advance()) {}
                const auto s_rec = eng_graph->spec_finish(nullptr);
                CHECK(s_rec == s_eager);
                const auto st_rec = nemochonk_decode_graph_stats(*eng_graph);
                CHECK(st_rec.captures > st_inv.captures && st_rec.replays > st_inv.replays);
                CHECK(st_rec.live_execs > 0u && st_rec.live_execs <= 8u);
                std::fprintf(stderr, "nemochonk-parity [EXL3 HF Decode Graph]: EXACT "
                                     "(captures=%llu replays=%llu invalidations=%llu live=%zu)\n",
                             (unsigned long long)st_rec.captures,
                             (unsigned long long)st_rec.replays,
                             (unsigned long long)st_rec.invalidations,
                             st_rec.live_execs);
            }
        }

        // Real integration test: >= 1 MiB slot_total + >= 64 KiB X3 trellises (O_DIRECT read_slice_body)
        // + 2-class HostExpertTier (X3 trunk + MXFP4 MTP) + AVX2 KH=6 CPU-lane + XW_PMOE_COLS=512 + dedup ring wrap!
        // HostExpertTier is intentionally disabled on host-coherent unified-memory GPUs (nemochonk_cuda_load.cpp).
        int dev_ht = 0, coherent_ht = 0;
        if (cudaGetDevice(&dev_ht) == cudaSuccess &&
            cudaDeviceGetAttribute(&coherent_ht, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev_ht) != cudaSuccess) {
            coherent_ht = 0;
        }
        if (!coherent_ht) {
            const fs::path ht_dir = dir / "nemochonk_exl3_hosttier_hf";
            fs::remove_all(ht_dir);
            fs::create_directories(ht_dir);
            constexpr int ht_nh = 2, ht_L = 512, ht_Fe = 1536;
            const int ht_E = mixed ? 48 : 40;  // the smaller mixed slots need more experts to reach the tier's minimum size
            write_exl3_config(ht_dir, "M*E", 256, ht_L, ht_Fe, ht_E, ht_nh);

            SafeWriter hsw;
            add_bf16(hsw, "tok_embeddings.weight", {uint64_t(V), uint64_t(D)}, 0.25f);
            add_bf16(hsw, "norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
            add_x3(hsw, "output", V, D, /*kh=*/12, 0.08f);
            add_f32(hsw, "wide_residual_readout.read_logit", {uint64_t(S)}, 0.1f, 0.0f);
            add_gdp_hf(hsw, 0);
            add_dsa_moe_hf(hsw, 1, ht_nh, ht_L, ht_Fe, ht_E);
            hsw.write(ht_dir / "model.safetensors");

            const fs::path ht_mtp = ht_dir / "NemoChonk-HT-MTP.gguf";
            write_mtp_sidecar(ht_mtp, 2, D, ht_nh, ht_L, ht_Fe, ht_E);

            GgufFile gh_f = gguf_open(ht_dir.string());
            nemochonk_overlay_mtp_gguf(gh_f, ht_mtp.string());
            const NemoChonkConfig cfg_ht = nemochonk_parse_config(gh_f);
            nemochonk_validate_schema(gh_f, cfg_ht);

            // Verify real O_DIRECT threshold (each X3 trellis is 294,912 B >= 65,536 B).
            const size_t x3_slot_b = expert_slot_b(gh_f, "blk.1.", ht_E), mx_slot_b = expert_slot_b(gh_f, "blk.2.", ht_E);
            CHECK(x3_slot_b / 2u >= 65536u && (x3_slot_b + mx_slot_b) >= (size_t(1) << 20));

            auto eng_ref = make_nemochonk_engine(gh_f, cfg_ht, 128, {0, uint32_t(cfg_ht.n_layer)}, {},
                                                 size_t(128) << 20, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
            eng_ref->set_ignore_eos(true);

            const size_t ht_partial_b = (x3_slot_b + mx_slot_b) * 6u;  // 6/36 slots/layer -> partial VRAM
            auto eng_ht = make_nemochonk_engine(gh_f, cfg_ht, 128, {0, uint32_t(cfg_ht.n_layer)}, {},
                                                ht_partial_b, size_t(64) << 20, nullptr, 0,
                                                /*enable_mtp=*/true);
            nemochonk_calibrate_cpu_lane(*eng_ht);
            nemochonk_fit_host_tier(*eng_ht);
            nemochonk_preload_banks(*eng_ht);
            eng_ht->set_ignore_eos(true);

            const auto * nc_ht = dynamic_cast<const NemoChonkCuda *>(eng_ht.get());
            CHECK(nc_ht != nullptr && nc_ht->host_tier != nullptr && nc_ht->host_tier_enabled_in_bank);
            CHECK(nc_ht->cpu_exec != nullptr && nc_ht->moe_cpu_eligible.size() == 2u &&
                  nc_ht->moe_cpu_eligible[0] == 1 && nc_ht->moe_cpu_eligible[1] == 1);

            std::vector<uint32_t> hp(24);
            for (size_t i = 0; i < hp.size(); ++i) hp[i] = uint32_t(3 + (i * 11) % (V - 3));
            std::vector<float> lr, lh;
            eng_ref->spec_begin(hp, 12, 3);
            CHECK(eng_ref->first_logits(lr));
            while (eng_ref->spec_advance()) {}
            const auto gr_out = eng_ref->spec_finish(nullptr);

            eng_ht->spec_begin(hp, 12, 3);
            CHECK(eng_ht->first_logits(lh));
            while (eng_ht->spec_advance()) {}
            uint64_t sht[5] = {};
            const auto gh_out = eng_ht->spec_finish(sht);

            // Turn 2: warm HostTier + AVX2 KH=6 CPU-lane prefill & decode parity + dedup ring wrap-around.
            std::vector<uint32_t> hp2(24);
            for (size_t i = 0; i < hp2.size(); ++i) hp2[i] = uint32_t(5 + (i * 13) % (V - 5));
            std::vector<float> lr2, lh2;
            eng_ref->spec_begin(hp2, 12, 3);
            CHECK(eng_ref->first_logits(lr2));
            while (eng_ref->spec_advance()) {}
            const auto gr2 = eng_ref->spec_finish(nullptr);

            eng_ht->spec_begin(hp2, 12, 3);
            CHECK(eng_ht->first_logits(lh2));
            while (eng_ht->spec_advance()) {}
            uint64_t sht2[5] = {};
            const auto gh2 = eng_ht->spec_finish(sht2);

            const auto hs = nc_ht->host_tier->stats();
            const auto hi_s = nc_ht->host_tier->index_stats();
            CHECK(gr_out.size() == 12u && gh_out.size() == 12u && sht[1] > 0 && sht2[1] > 0);
            CHECK(hs.loads > 0 && hi_s.hits > 0 && hi_s.misses > 0);
            check_logits_parity("[EXL3 HF HostTier+O_DIRECT+AVX2 KH=6] cold 24-tok prefill", lr, lh, 0.08, 0.999);
            check_logits_parity("[EXL3 HF HostTier+O_DIRECT+AVX2 KH=6] warm 24-tok prefill", lr2, lh2, 0.08, 0.999);
            CHECK(gh_out == gr_out && gh2 == gr2);
            std::fprintf(stderr, "nemochonk-parity [EXL3 HF HostTier+O_DIRECT+AVX2 KH=6+MTP]: EXACT "
                                 "(loads=%llu hits=%llu misses=%llu x3_dedup_seq=%u drafted=%llu)\n",
                         (unsigned long long)hs.loads,
                         (unsigned long long)hi_s.hits,
                         (unsigned long long)hi_s.misses,
                         nc_ht->x3_dedup_seq,
                         (unsigned long long)(sht[1] + sht2[1]));

            // Verify blocks up to n = 8 (draft depth 7), decode logits after them, and a layer-outer super-window prefill,
            // over the three expert placements: full bank, partial bank + host tier + CPU lane, partial bank from disk.
            setenv("TQLLM_HOST_TIER", "off", 1);
            auto eng_disk = make_nemochonk_engine(gh_f, cfg_ht, 128, {0, uint32_t(cfg_ht.n_layer)}, {},
                                                  ht_partial_b, size_t(64) << 20, nullptr, 0, /*enable_mtp=*/true);
            unsetenv("TQLLM_HOST_TIER");
            eng_disk->set_ignore_eos(true);
            CHECK(dynamic_cast<const NemoChonkCuda *>(eng_disk.get())->host_tier == nullptr);
            std::vector<uint32_t> pf96(96);
            for (size_t i = 0; i < pf96.size(); ++i) pf96[i] = uint32_t(3 + (i * 17) % (V - 3));
            struct Placement { const char * tag; Engine * eng; };
            const Placement placements[3] = {{"full bank", eng_ref.get()}, {"host tier", eng_ht.get()}, {"from disk", eng_disk.get()}};
            std::vector<uint32_t> deep_ref;
            std::vector<float> dec_ref, sw_ref;
            for (const auto & pl : placements) {
                pl.eng->spec_begin(hp, 32, 7);
                while (pl.eng->spec_advance()) {}
                uint64_t sd[5] = {};
                const auto deep = pl.eng->spec_finish(sd);
                CHECK(deep.size() == 32u && sd[1] > 0);
                std::vector<float> dec, one(static_cast<size_t>(V)), sw(static_cast<size_t>(V));
                for (uint32_t t = 0; t < 12u; ++t) {
                    (void)pl.eng->step(uint32_t(3u + (t * 9u) % 100u), t, true, nullptr);
                    CHECK(cudaMemcpy(one.data(), pl.eng->logits(), one.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                    dec.insert(dec.end(), one.begin(), one.end());
                }
                auto * nc = dynamic_cast<NemoChonkCuda *>(pl.eng);
                (void)nc->prefill_super_window(pf96.data(), 0, int(pf96.size()), /*do_sample=*/true, /*need_logits_on_rank0=*/true,
                                               /*client=*/true, /*ingest_mtp=*/false, uint32_t(pf96.size()));
                CHECK(cudaMemcpy(sw.data(), nc->scores, sw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                if (deep_ref.empty()) {
                    deep_ref = deep; dec_ref = dec; sw_ref = sw;
                    // the reference placement itself: super-window prefill against the same tokens one by one
                    for (size_t t = 0; t < pf96.size(); ++t)
                        (void)pl.eng->step(pf96[t], uint32_t(t), t + 1 == pf96.size(), nullptr);
                    CHECK(cudaMemcpy(one.data(), pl.eng->logits(), one.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                    check_logits_parity("[EXL3 HF 96-tok super-window] full bank vs step", one, sw, 0.12, 0.998);
                }
                const double d_dec = max_abs_diff(dec_ref, dec), c_dec = cosine_sim(dec_ref, dec);
                std::fprintf(stderr, "nemochonk-parity [EXL3 HF %s] n<=8 verify tokens %s, 12 decode steps max_abs=%.6f cos=%.7f logits=%016llx\n",
                             pl.tag, deep == deep_ref ? "EXACT" : "DIFFER", d_dec, c_dec,
                             (unsigned long long)fnv1a(dec.data(), dec.size() * sizeof(float)));
                CHECK(deep == deep_ref && d_dec < 0.08 && c_dec > 0.999);
                check_logits_parity((std::string("[EXL3 HF 96-tok super-window] ") + pl.tag).c_str(), sw_ref, sw, 0.12, 0.998);
            }

            // CPU reference of the same folder against the full bank (the small model above has 256-row experts; these run
            // the 512-column prompt kernels).
            NemoChonkCpuRef cpu_ht(gh_f, cfg_ht);
            const auto ref_ht = cpu_ht.forward_sequence(x_ids);
            for (size_t t = 0; t < x_ids.size(); ++t)
                (void)eng_ref->step(uint32_t(x_ids[t]), uint32_t(t), t + 1 == x_ids.size(), nullptr);
            std::vector<float> got_ht(static_cast<size_t>(V));
            CHECK(cudaMemcpy(got_ht.data(), eng_ref->logits(), got_ht.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            check_logits_parity("[EXL3 HF 512x1536 experts] CUDA vs CPU-ref",
                                std::vector<float>(ref_ht.end() - ptrdiff_t(V), ref_ht.end()), got_ht, 0.08, 0.999);

            int n_dev = 0;
            if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev >= 2 && device_caps(1).mma_m16n8) {
                EngineOptions o1, o2;
                o1.fit = o2.fit = false;
                o1.fit_target_mb = o2.fit_target_mb = 64;
                o2.split_layers = true;
                o2.split_at = {1};
                Model m1(ht_dir.string(), "", 128, 1, o1), m2(ht_dir.string(), "", 128, 1, o2);
                m1.set_ignore_eos(true);
                m2.set_ignore_eos(true);
                const auto t1 = m1.generate_spec(hp, 16, 3, nullptr), t2 = m2.generate_spec(hp, 16, 3, nullptr);
                CHECK(t1.size() == 16u && t1 == t2);
                std::fprintf(stderr, "nemochonk-parity [EXL3 HF] 2-GPU in-process --split layer: EXACT\n");
            }
        }

        // A padded slot that lost its record is an error at that step, eager and in a captured graph, on one GPU and on a
        // rank that only passes the peer's token on (its MoE layer is not on the last rank).
        if (mixed) {
            const fs::path f_dir = dir / "nemochonk_exl3_slot_fault_hf";
            fs::remove_all(f_dir);
            fs::create_directories(f_dir);
            write_exl3_config(f_dir, "M*EM", 256, L, Fe, E, nh);
            SafeWriter fw;
            add_bf16(fw, "tok_embeddings.weight", {uint64_t(V), uint64_t(D)}, 0.25f);
            add_bf16(fw, "norm.weight", {uint64_t(D)}, 0.05f, 1.0f);
            add_x3(fw, "output", V, D, /*kh=*/12, 0.08f);
            add_f32(fw, "wide_residual_readout.read_logit", {uint64_t(S)}, 0.1f, 0.0f);
            add_gdp_hf(fw, 0);
            add_dsa_moe_hf(fw, 1, nh, L, Fe, E);
            add_gdp_hf(fw, 3);
            fw.write(f_dir / "model.safetensors");
            const GgufFile gf = gguf_open(f_dir.string());
            const NemoChonkConfig cfg_f = nemochonk_parse_config(gf);
            CHECK(cfg_f.n_layer == 3 && cfg_f.layers[1].has_moe && !cfg_f.layers[2].has_moe);

            // Steps the engine with intact slots, clears every up-projection record of its bank, steps once more.
            auto reports = [&](NemoChonkCuda & nc, bool graphs) {
                nc.set_ignore_eos(true);
                nc.decode_graphs.disabled = !graphs;
                uint32_t pos = 0;
                for (; pos < 12u; ++pos) (void)nc.step(3u + pos, pos, true, nullptr);
                if (nc.bank) {
                    CHECK((nemochonk_decode_graph_stats(nc).replays > 0u) == graphs);
                    const Mat u = nc.bank->bank_mat(0, 1);
                    CHECK(cudaMemset2D(const_cast<void *>(u.p), u.layout, 0, sizeof(X3Record), size_t(u.rows / Fe)) == cudaSuccess);
                    CHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
                }
                try { (void)nc.step(3u + pos, pos, true, nullptr); }
                catch (const std::runtime_error & e) { return std::string(e.what()).find("does not hold the trellis") != std::string::npos; }
                return false;
            };
            auto open_rank = [&](LayerRange r, std::shared_ptr<TpComm> comm) {
                auto e = make_nemochonk_engine(gf, cfg_f, 128, r, std::move(comm), size_t(64) << 20, size_t(64) << 20, nullptr, 0,
                                               /*enable_mtp=*/false);
                nemochonk_fit_host_tier(*e);
                nemochonk_preload_banks(*e);  // as the server does: the captured graph needs every expert in the bank
                return e;
            };
            for (const bool graphs : {false, true}) {
                auto e1 = open_rank({0, 3}, {});
                CHECK(reports(dynamic_cast<NemoChonkCuda &>(*e1), graphs));
                int n_dev = 0;
                if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2 || !device_caps(1).mma_m16n8) continue;
                auto comms = TpComm::make_inproc({0, 1});
                auto tail = std::async(std::launch::async, [&] {
                    CHECK(cudaSetDevice(1) == cudaSuccess);
                    auto e = open_rank({2, 3}, comms[1]);
                    return reports(dynamic_cast<NemoChonkCuda &>(*e), graphs);
                });
                {
                    auto e = open_rank({0, 2}, comms[0]);
                    CHECK(reports(dynamic_cast<NemoChonkCuda &>(*e), graphs));
                    (void)tail.get();
                }
                std::fprintf(stderr, "nemochonk-parity [EXL3 HF] 2-GPU split: a cleared slot on rank 0 is reported (%s)\n",
                             graphs ? "graph replay" : "eager");
            }
            std::fprintf(stderr, "nemochonk-parity [EXL3 HF] a cleared slot is reported at its step, eager and graph replay\n");
        }
#endif
    };
    run_nemochonk_exl3_ref_tests(/*mixed=*/false);
    run_nemochonk_exl3_ref_tests(/*mixed=*/true);
}

#ifdef NEMOCHONK_TEST_CUDA
void run_nemochonk_nvfp4g_parity_test(const std::filesystem::path & dir) {
    using namespace tqllm;
    // Compare end-to-end NemoChonkCuda greedy tokens + logits between:
    //   1. BF16 dense weights loaded with --dense-quant nvfp4
    //   2. Pre-stored GGML_NVFP4G (323) dense weights loaded with --dense-quant off
    constexpr int V = 64, D = 128, S = 3, nh = 4, nkv = 1, hd = 32;
    constexpr int ih = 2, id = 16, itk = 4;
    constexpr int gh = 4, gdk = 32, gdv = 32, ginner = gh * gdv, gr = 3, gck = 4;
    constexpr int ff_dense = 128, n_exp = 6, k_used = 2, latent = 128, ff_exp = 128;

    GgufWriter g_bf, g_nv;
    auto init_meta = [&](GgufWriter & g) {
        g.kv_str("general.architecture", "nemochonk");
        g.kv_u32("nemochonk.block_count", 4);
        g.kv_u32("nemochonk.context_length", 128);
        g.kv_u32("nemochonk.embedding_length", D);
        g.kv_u32("nemochonk.vocab_size", V);
        g.kv_u32("nemochonk.attention.head_count", nh);
        g.kv_u32_arr("nemochonk.attention.head_count_kv", {0, 0, nkv, 0});
        g.kv_u32("nemochonk.attention.key_length", hd);
        g.kv_u32("nemochonk.attention.value_length", hd);
        g.kv_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
        g.kv_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
        g.kv_u32("nemochonk.attention.indexer.head_count", ih);
        g.kv_u32("nemochonk.attention.indexer.key_length", id);
        g.kv_u32("nemochonk.attention.indexer.top_k", itk);
        g.kv_u32("nemochonk.ssm.conv_kernel", gck);
        g.kv_u32("nemochonk.ssm.group_count", gh);
        g.kv_u32("nemochonk.ssm.state_size", gdk);
        g.kv_u32("nemochonk.ssm.time_step_rank", gh);
        g.kv_u32("nemochonk.ssm.inner_size", ginner);
        g.kv_u32("nemochonk.hyper_connection.count", S);
        g.kv_u32_arr("nemochonk.feed_forward_length", {ff_dense, 0, 0, 0});
        g.kv_u32_arr("nemochonk.expert_feed_forward_length", {0, 0, ff_exp, 0});
        g.kv_u32("nemochonk.expert_count", n_exp);
        g.kv_u32("nemochonk.expert_used_count", k_used);
        g.kv_u32("nemochonk.expert_shared_count", 1);
        g.kv_u32("nemochonk.moe_latent_size", latent);
        g.kv_f32("nemochonk.expert_weights_scale", 3.16f);
        g.kv_bool("nemochonk.expert_weights_norm", true);
        g.kv_str("nemochonk.router_bias_space", "score");
        g.kv_f32("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
        g.kv_u32("tokenizer.ggml.eos_token_id", 2);
    };
    init_meta(g_bf);
    init_meta(g_nv);

    Rng rng{0x123456789abcdef0ull};
    auto bf16_grid = [](std::vector<float> v) {
        for (float & x : v) x = bf16_to_f32(f32_to_bf16(x));
        return v;
    };
    auto add_mat = [&](const std::string & name, int rows, int cols, bool store_nvfp4, float scale = 0.15f) {
        const auto raw_bf = to_bf16_bytes(bf16_grid(rng.vec(size_t(rows) * size_t(cols), scale)));
        g_bf.add_tensor(name, GGML_BF16, {uint64_t(cols), uint64_t(rows)}, raw_bf);
        if (store_nvfp4 && !nemochonk_name_is_dense_quant_sensitive(name) &&
            nemochonk_should_quantize_dense_mat(GGML_BF16, rows, cols, NemoChonkDenseQuant::NvFp4, false) &&
            (cols % 128) == 0) {
            g_nv.add_tensor(name, GGML_NVFP4G, {uint64_t(cols), uint64_t(rows)},
                            to_nvfp4g_bytes_from_bf16(raw_bf, rows, cols));
        } else {
            g_nv.add_tensor(name, GGML_BF16, {uint64_t(cols), uint64_t(rows)}, raw_bf);
        }
    };
    auto add_vec = [&](const std::string & name, int n, float bias = 1.0f, float scale = 0.1f) {
        auto v = rng.vec(size_t(n), scale);
        for (float & x : v) x += bias;
        const auto raw = to_f32_bytes(v);
        g_bf.add_tensor(name, GGML_F32, {uint64_t(n)}, raw);
        g_nv.add_tensor(name, GGML_F32, {uint64_t(n)}, raw);
    };
    auto add_hc = [&](const std::string & pl, const std::string & kind) {
        add_vec(pl + "hc_" + kind + "_read.weight", S, 0.5f, 0.1f);
        if (kind != "moe") {
            add_vec(pl + "hc_" + kind + "_write.weight", S, 1.0f, 0.1f);
            std::vector<float> mat(S * S, 0.0f);
            for (int s = 0; s < S; ++s) mat[size_t(s * S + s)] = 0.95f;
            const auto raw = to_f32_bytes(mat);
            g_bf.add_tensor(pl + "hc_" + kind + "_mix.weight", GGML_F32, {S, S}, raw);
            g_nv.add_tensor(pl + "hc_" + kind + "_mix.weight", GGML_F32, {S, S}, raw);
        }
    };

    add_mat("token_embd.weight", V, D, false, 0.3f);
    add_mat("output.weight", V, D, true, 0.2f);
    add_vec("output_norm.weight", D, 1.0f, 0.05f);
    add_vec("hc_head_read.weight", S, 0.5f, 0.1f);

    const bool is_gdp_blk[4] = {true, true, false, true};
    for (int b = 0; b < 4; ++b) {
        const std::string pl = "blk." + std::to_string(b) + ".";
        add_vec(pl + "attn_norm.weight", D, 1.0f, 0.05f);
        add_hc(pl, "attn");
        if (is_gdp_blk[b]) {
            add_mat(pl + "attn_q.weight", gh * gdk, D, true);
            add_mat(pl + "attn_k.weight", gh * gr * gdk, D, true);
            add_mat(pl + "attn_v.weight", gh * gr * gdv, D, true);
            add_mat(pl + "attn_output.weight", D, ginner, true);
            add_mat(pl + "attn_gate.weight", ginner, D, true);
            add_mat(pl + "ssm_alpha.weight", gh, D, false);
            add_mat(pl + "ssm_beta.weight", gh * gr, D, false);
            auto ssm_a = rng.vec(gh, 0.3f);
            for (float & x : ssm_a) x = -std::exp(x);
            g_bf.add_tensor(pl + "ssm_a.weight", GGML_F32, {gh}, to_f32_bytes(ssm_a));
            g_nv.add_tensor(pl + "ssm_a.weight", GGML_F32, {gh}, to_f32_bytes(ssm_a));
            add_vec(pl + "ssm_dt.bias", gh, 0.0f, 0.2f);
            add_vec(pl + "ssm_norm.weight", ginner, 1.0f, 0.05f);
            const int ch = gh * (gdk + gr * (gdk + gdv));
            const auto conv_raw = to_f32_bytes(rng.vec(size_t(ch * gck), 0.2f));
            g_bf.add_tensor(pl + "ssm_conv1d.weight", GGML_F32, {uint64_t(gck), uint64_t(ch)}, conv_raw);
            g_nv.add_tensor(pl + "ssm_conv1d.weight", GGML_F32, {uint64_t(gck), uint64_t(ch)}, conv_raw);
        } else {
            add_mat(pl + "attn_q.weight", nh * hd, D, true);
            add_mat(pl + "attn_k.weight", hd, D, true);
            add_mat(pl + "attn_v.weight", hd, D, true);
            add_mat(pl + "attn_output.weight", D, nh * hd, true);
            add_vec(pl + "indexer.q_norm.weight", D, 1.0f, 0.05f);
            add_vec(pl + "indexer.q_norm.bias", D, 0.0f, 0.05f);
            add_vec(pl + "indexer.k_norm.weight", id, 1.0f, 0.05f);
            add_vec(pl + "indexer.k_norm.bias", id, 0.0f, 0.05f);
            add_mat(pl + "indexer.attn_q_b.weight", ih * id, D, true);
            add_mat(pl + "indexer.attn_k.weight", id, D, false);
            add_mat(pl + "indexer.proj.weight", ih, D, false);
        }
        if (b == 0) {
            add_vec(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
            add_hc(pl, "ffn");
            add_mat(pl + "ffn_up.weight", ff_dense, D, true);
            add_mat(pl + "ffn_down.weight", D, ff_dense, true);
        } else if (b == 2) {
            add_vec(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
            add_hc(pl, "ffn");
            add_hc(pl, "moe");
            add_vec(pl + "ffn_pre_exp_norm.weight", D, 1.0f, 0.05f);
            add_mat(pl + "ffn_gate_inp.weight", n_exp, D, false);
            add_vec(pl + "exp_probs_b.bias", n_exp, 0.0f, 0.05f);
            add_mat(pl + "ffn_latent_down.weight", latent, D, true);
            add_mat(pl + "ffn_latent_up.weight", D, latent, true);
            add_vec(pl + "ffn_routed_norm.weight", latent, 1.0f, 0.05f);
            add_mat(pl + "ffn_up_shexp.weight", ff_exp, D, true);
            add_mat(pl + "ffn_down_shexp.weight", D, ff_exp, true);
            std::vector<char> up_all, dn_all;
            for (int e = 0; e < n_exp; ++e) {
                const auto q1 = quantize_mxfp4_both(rng.vec(size_t(ff_exp * latent), 0.2f), ff_exp, latent);
                const auto q2 = quantize_mxfp4_both(rng.vec(size_t(latent * ff_exp), 0.2f), latent, ff_exp);
                up_all.insert(up_all.end(), q1.ggml_bytes.begin(), q1.ggml_bytes.end());
                dn_all.insert(dn_all.end(), q2.ggml_bytes.begin(), q2.ggml_bytes.end());
            }
            g_bf.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4, {latent, ff_exp, n_exp}, up_all);
            g_bf.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4, {ff_exp, latent, n_exp}, dn_all);
            g_nv.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4, {latent, ff_exp, n_exp}, up_all);
            g_nv.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4, {ff_exp, latent, n_exp}, dn_all);
        }
    }

    const auto p_bf = dir / "nemochonk_bf16_nvfp4_ref.gguf";
    const auto p_nv = dir / "nemochonk_stored_nvfp4g.gguf";
    g_bf.write(p_bf);
    g_nv.write(p_nv);

    EngineOptions opt_bf;
    opt_bf.fit = false;
    opt_bf.fit_target_mb = 64;
    opt_bf.dense_quant = "nvfp4";
    EngineOptions opt_nv = opt_bf;
    opt_nv.dense_quant = "off";

    const std::vector<uint32_t> prompt = {1, 5, 11, 23, 7, 19, 3, 29, 13, 31};
    auto run_model = [&](const std::filesystem::path & path, const EngineOptions & opt,
                         std::vector<float> & out_logits) -> std::vector<uint32_t> {
        Model m(path.string(), "", 64, 1, opt);
        m.set_ignore_eos(true);
        const auto toks = m.generate_spec(prompt, 12, -1, nullptr);
        out_logits.resize(V);
        const GgufFile gf = gguf_open(path.string());
        const NemoChonkConfig cf = nemochonk_parse_config(gf);
        const NemoChonkDenseQuant dq = opt.dense_quant == "nvfp4" ? NemoChonkDenseQuant::NvFp4 : NemoChonkDenseQuant::Off;
        auto eng = make_nemochonk_engine(gf, cf, 64, {0, uint32_t(cf.n_layer)}, {}, size_t(8) << 20,
                                         size_t(64) << 20, nullptr, 0, false, true, -1, 0, dq);
        CHECK(eng->prefill_state(prompt, 0));
        (void)eng->step(toks[0], uint32_t(prompt.size()), true, nullptr);
        CHECK(cudaMemcpy(out_logits.data(), eng->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        return toks;
    };

    std::vector<float> logits_bf, logits_nv;
    const auto toks_bf = run_model(p_bf, opt_bf, logits_bf);
    const auto toks_nv = run_model(p_nv, opt_nv, logits_nv);
    const double ldiff = max_abs_diff(logits_bf, logits_nv);
    std::fprintf(stderr, "nemochonk-stored-nvfp4g-parity: greedy=%s logits_max_abs=%.7f\n",
                 toks_bf == toks_nv ? "EXACT" : "DIFF", ldiff);
    CHECK(toks_bf == toks_nv);
    CHECK(ldiff == 0.0);
}
#endif

}  // namespace nemochonk_test
