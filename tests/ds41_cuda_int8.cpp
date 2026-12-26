// DeepSeek-V4.1 dense INT8 prefill parity tests (Direct EXL3 with nh=32 fused FP16/FP8 MQA + shared qa/kv x8,
// multi_attn pf.dq_slab, super-prefill layer_dq halving, o_groups=1, mixed F32 shared_down regression,
// reference_quant=false / prefill_int8=0 guards, and GGUF Q4_K Slab dense path).
// Part of test-ds41-cuda-parity.
#include "device_caps.hpp"
#include "ds41_config.hpp"
#include "ds41_cuda_impl.hpp"
#include "gguf.hpp"
#include "hf_test_util.hpp"
#include "int8_gemm.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace tqllm;

namespace {
int g_i8_failures = 0;
void check(bool ok, const std::string &what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_i8_failures;
    }
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<float>::infinity();
    float md = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

// Synthetic 1-layer EXL3 target model exercising production DS41 dense INT8 paths:
// - nh=32, D=512, rd=64 -> hits fused FP16/FP8 MQA (`att_is_half_fp8 == true`) when og > 1.
// - quantized trellis `attn.wkv` -> hits `shared_x8` across `qa` and `kv`.
// - optional `og=1` and `f32_shared_down=true` -> tests ungrouped OA INT8 and mixed F32 shared_down regression.
std::string write_exl3_i8_fixture(const std::string &parent_dir, const char *tag,
                                  uint64_t nh, uint64_t og, bool f32_shared_down) {
    namespace fs = std::filesystem;
    using ST = tqllm_test::SafetensorEntry;
    const fs::path dir = fs::path(parent_dir) / tag;
    fs::remove_all(dir);
    fs::create_directories(dir);

    const uint64_t H = 1024, F = 1024, V = 128, qr = 384, orank = 128, hc = 4;
    const uint64_t D = 512, rd = 64, E = 2, ih = 16, idim = 64, swa_w = 128, idx_topk = 16, cblk = 8;
    {
        std::ofstream(dir / "config.json")
            << R"({"architectures":["DeepseekV41ForCausalLM"],"vocab_size":)" << V
            << R"(,"hidden_size":)" << H << R"(,"num_hidden_layers":1,"num_attention_heads":)" << nh
            << R"(,"head_dim":)" << D << R"(,"qk_rope_head_dim":)" << rd << R"(,"q_lora_rank":)" << qr
            << R"(,"o_groups":)" << og << R"(,"o_lora_rank":)" << orank
            << R"(,"sliding_window":)" << swa_w << R"(,"max_position_embeddings":16384)"
            << R"(,"rope_theta":10000,"compress_rope_theta":100000,"rms_norm_eps":1e-6)"
            << R"(,"hc_mult":)" << hc << R"(,"hc_sinkhorn_iters":10,"hc_eps":1e-6)"
            << R"(,"n_routed_experts":)" << E << R"(,"num_experts_per_tok":2,"n_shared_experts":1)"
            << R"(,"moe_intermediate_size":)" << F << R"(,"routed_scaling_factor":1.0,"norm_topk_prob":true,"swiglu_limit":10.0)"
            << R"(,"index_n_heads":)" << ih << R"(,"index_head_dim":)" << idim
            << R"(,"index_topk":)" << idx_topk << R"(,"candidate_block_size":)" << cblk
            << R"(,"candidate_topk_blocks":8,"candidate_source_layer_id":0)"
            << R"(,"compress_ratios":[2],"kv_source_layer_ids":[0],"index_source_layer_ids":[0],"engram_layer_ids":[])"
            << R"(,"engram_max_ngram_size":3,"engram_n_heads":2,"engram_head_dim":32)"
            << R"(,"engram_pad_token_id":2,"engram_vocab_size":16,"bos_token_id":0,"eos_token_id":1,"pad_token_id":2})";
        std::string vocab = R"({"a":3,"b":4)";
        for (uint64_t i = 5; i < V; ++i) vocab += ",\"t" + std::to_string(i) + "\":" + std::to_string(i);
        vocab += "}";
        std::ofstream(dir / "tokenizer.json") << R"({"model":{"vocab":)" << vocab
            << R"(,"merges":["a b"]},"added_tokens":[{"id":0,"content":"<bos>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<pad>","special":true}]})";
        std::ofstream(dir / "tokenizer_config.json") << R"({"bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>"})";
    }
    std::map<std::string, ST> ts;
    ts["embed.weight"] = {"BF16", {V, H}, tqllm_test::bf16_rand_bytes(V * H, 101, 0.25f)};
    ts["norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, 102, 0.05f, 1.0f)};
    tqllm_test::add_rand_trellis(ts, "head", H, V, 103);
    const std::string p = "layers.0.";
    ts[p + "attn_norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, 201, 0.05f, 1.0f)};
    ts[p + "ffn_norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, 202, 0.05f, 1.0f)};
    tqllm_test::add_rand_trellis(ts, p + "attn.wq_a", H, qr, 203);
    ts[p + "attn.q_norm.weight"] = {"BF16", {qr}, tqllm_test::bf16_rand_bytes(qr, 204, 0.05f, 1.0f)};
    tqllm_test::add_rand_trellis(ts, p + "attn.wq_b", qr, nh * D, 205);
    tqllm_test::add_rand_trellis(ts, p + "attn.wkv", H, D, 206);
    ts[p + "attn.kv_norm.weight"] = {"BF16", {D}, tqllm_test::bf16_rand_bytes(D, 207, 0.05f, 1.0f)};
    ts[p + "attn.attn_sink"] = {"F32", {nh}, tqllm_test::f32_rand_bytes(nh, 208, 0.1f)};
    if (og == 1) {
        tqllm_test::add_rand_trellis(ts, p + "attn.wo_a", nh * D, orank, 210);
    } else {
        for (uint64_t gr = 0; gr < og; ++gr)
            tqllm_test::add_rand_trellis(ts, p + "attn.wo_a.slice." + std::to_string(gr), (nh * D) / og, orank, 210 + uint32_t(gr));
    }
    tqllm_test::add_rand_trellis(ts, p + "attn.wo_b", og * orank, H, 215);
    for (const char *k : {"attn", "ffn"}) {
        const uint64_t mix = (2 + hc) * hc;
        const uint32_t ks = std::strcmp(k, "attn") == 0 ? 220u : 225u;
        ts[p + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, tqllm_test::f32_rand_bytes(mix * hc * H, ks, 0.02f)};
        ts[p + "hc_" + k + "_base"] = {"F32", {mix}, tqllm_test::f32_rand_bytes(mix, ks + 1, 0.05f)};
        ts[p + "hc_" + k + "_scale"] = {"F32", {3}, tqllm_test::f32_rand_bytes(3, ks + 2, 0.02f, 0.1f)};
    }
    ts[p + "attn.compressor.wkv.weight"] = {"F16", {D, H}, tqllm_test::f16_rand_bytes(D * H, 230, 0.1f)};
    ts[p + "attn.compressor.norm.weight"] = {"BF16", {D}, tqllm_test::bf16_rand_bytes(D, 231, 0.05f, 1.0f)};
    ts[p + "attn.compressor.wgate.weight"] = {"F16", {D, H}, tqllm_test::f16_rand_bytes(D * H, 232, 0.1f)};
    ts[p + "attn.indexer.wk.weight"] = {"F16", {idim, D}, tqllm_test::f16_rand_bytes(idim * D, 233, 0.1f)};
    ts[p + "attn.indexer.k_norm.weight"] = {"BF16", {idim}, tqllm_test::bf16_rand_bytes(idim, 234, 0.05f, 1.0f)};
    tqllm_test::add_rand_trellis(ts, p + "attn.indexer.wq_b", qr, ih * idim, 235);
    ts[p + "attn.indexer.weights_proj.weight"] = {"F16", {ih, H}, tqllm_test::f16_rand_bytes(ih * H, 236, 0.1f)};
    ts[p + "ffn.gate.weight"] = {"F16", {E, H}, tqllm_test::f16_rand_bytes(E * H, 250, 0.15f)};
    ts[p + "ffn.gate.bias"] = {"F32", {E}, tqllm_test::f32_rand_bytes(E, 251, 0.05f)};
    tqllm_test::add_rand_trellis(ts, p + "ffn.shared_experts.w1", H, F, 252);
    tqllm_test::add_rand_trellis(ts, p + "ffn.shared_experts.w3", H, F, 253);
    if (f32_shared_down) {
        ts[p + "ffn.shared_experts.w2.weight"] = {"F32", {H, F}, tqllm_test::f32_rand_bytes(H * F, 254, 0.04f)};
    } else {
        tqllm_test::add_rand_trellis(ts, p + "ffn.shared_experts.w2", F, H, 254);
    }
    for (uint64_t e = 0; e < E; ++e) {
        const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
        tqllm_test::add_rand_trellis(ts, ep + "w1", H, F, 260 + uint32_t(e * 3));
        tqllm_test::add_rand_trellis(ts, ep + "w3", H, F, 261 + uint32_t(e * 3));
        tqllm_test::add_rand_trellis(ts, ep + "w2", F, H, 262 + uint32_t(e * 3));
    }
    tqllm_test::write_safetensors(dir / "model.safetensors", ts);
    return dir.string();
}

// Deterministic valid Q4_K bytes (144 B / 256 weights) for Slab dense INT8 parity.
std::vector<char> make_q4k_bytes(int rows, int cols, uint32_t seed) {
    const size_t nblk = size_t(rows) * size_t(cols / 256);
    std::vector<char> out(nblk * 144u, 0);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bdist(0, 255);
    const uint16_t d = 0x2900u, dmin = 0x2500u;  // small positive FP16 scales
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t *p = reinterpret_cast<uint8_t *>(out.data()) + b * 144u;
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &dmin, 2);
        for (size_t i = 4; i < 16; ++i) p[i] = uint8_t((b + i) & 0x3fu);
        for (size_t i = 16; i < 144; ++i) p[i] = uint8_t(bdist(rng));
    }
    return out;
}

void test_exl3_direct_and_edge_cases(const std::string &parent_dir) {
    const std::string dir = write_exl3_i8_fixture(parent_dir, "synth-ds41-exl3-i8-h32", 32, 2, false);
    const GgufFile g = gguf_open(dir);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);
    const uint32_t ctx = 5120, V = uint32_t(cfg.vocab);

    auto run_eng = [&](const GgufFile &gf, const Ds41Config &c, const std::vector<uint32_t> &prompt,
                       int win, int i8_opt, bool ref_quant, std::vector<float> &lg_out,
                       size_t *out_ldq = nullptr) {
        auto eng = make_ds41_engine(gf, c, ctx, {0, uint32_t(c.n_layer)}, {}, 0, ref_quant, 0, nullptr, false,
                                    0, "", false, i8_opt);
        eng->set_ignore_eos(true);
        ds41_set_prefill_window(*eng, win);
        auto &ds = static_cast<Ds41Cuda &>(*eng);
        if (!ref_quant || i8_opt == 0) check(ds.i8_gemm == nullptr, "ref_quant=false or prefill_int8=0 disables Int8Gemm");
        if (ref_quant && i8_opt == 1) check(ds.i8_gemm != nullptr, "prefill_int8=1 enables Int8Gemm on EXL3 dense weights");
        if (ref_quant && i8_opt < 0 && tqllm_cuda::Int8Gemm::default_on())
            check(ds.i8_gemm != nullptr, "prefill_int8=auto enables Int8Gemm by default on EXL3 dense weights");
        eng->chunked_prefill()->spec_prefill_begin(prompt, 4, -1);
        if (out_ldq && ds.super_pf_work) *out_ldq = ds.super_pf_work->layer_dq_bytes;
        while (eng->chunked_prefill()->spec_prefill_step()) {}
        check(eng->first_logits(lg_out), "dense INT8 parity: first_logits ready");
        while (eng->spec_advance()) {}
        return eng->spec_finish(nullptr);
    };

    // 1) reference_quant=false guard, auto-ON check on EXL3, and short prompt/decode bitwise identity.
    {
        std::vector<uint32_t> short_p(12);
        for (size_t i = 0; i < short_p.size(); ++i) short_p[i] = uint32_t((i * 11u + 5u) % V);
        std::vector<float> lg_nr, lg_auto, lg0, lg1;
        (void)run_eng(g, cfg, short_p, 2048, 1, false, lg_nr);
        (void)run_eng(g, cfg, short_p, 2048, -1, true, lg_auto);
        const auto t0 = run_eng(g, cfg, short_p, 2048, 0, true, lg0);
        const auto t1 = run_eng(g, cfg, short_p, 2048, 1, true, lg1);
        check(t0 == t1 && std::memcmp(lg0.data(), lg1.data(), size_t(V) * sizeof(float)) == 0 &&
              std::memcmp(lg0.data(), lg_auto.data(), size_t(V) * sizeof(float)) == 0,
              "dense INT8 parity: short prompt + T=1 decode stays bit-identical to FP16");
    }

    // 2) Window prefill n=384 (nh=32 -> hits att_is_half_fp8 + shared_x8 qa/kv + grouped oa->ob + shared_sublayer).
    {
        std::vector<uint32_t> p(384);
        for (size_t i = 0; i < p.size(); ++i) p[i] = uint32_t((i * 13u + (i / 17u) * 5u + 3u) % V);
        std::vector<float> lg0, lg1;
        const auto t0 = run_eng(g, cfg, p, 2048, 0, true, lg0);
        const auto t1 = run_eng(g, cfg, p, 2048, 1, true, lg1);
        const float md = max_abs_diff(lg0, lg1);
        const double cs = cosine_sim(lg0, lg1);
        std::fprintf(stderr, "ds41 dense INT8 nh=32 fused-mqa (384t) vs FP16: max_abs=%.4g cos=%.6f tok0=%u/%u\n",
                     md, cs, t0.empty() ? 0u : t0[0], t1.empty() ? 0u : t1[0]);
        check(md < 0.20f && cs > 0.998 && !t0.empty() && t0[0] == t1[0],
              "dense INT8 nh=32 fused-mqa window matches FP16 (max_abs=" + std::to_string(md) +
                  ", cos=" + std::to_string(cs) + ")");
    }

    // 3) Non-super multi_attn window (n=1152 > 960 -> hits pf.dq_slab caching of ob_i8/oa_i8/qb_i8).
    {
        std::vector<uint32_t> p(1152);
        for (size_t i = 0; i < p.size(); ++i) p[i] = uint32_t((i * 19u + (i / 13u) * 3u + 3u) % V);
        std::vector<float> lg0, lg1;
        const auto t0 = run_eng(g, cfg, p, 2048, 0, true, lg0);
        const auto t1 = run_eng(g, cfg, p, 2048, 1, true, lg1);
        const float md = max_abs_diff(lg0, lg1);
        const double cs = cosine_sim(lg0, lg1);
        std::fprintf(stderr, "ds41 dense INT8 multi_attn (1152t) vs FP16: max_abs=%.4g cos=%.6f tok0=%u/%u\n",
                     md, cs, t0.empty() ? 0u : t0[0], t1.empty() ? 0u : t1[0]);
        check(md < 0.20f && cs > 0.998 && !t0.empty() && t0[0] == t1[0],
              "dense INT8 non-super multi_attn matches FP16 (max_abs=" + std::to_string(md) +
                  ", cos=" + std::to_string(cs) + ")");
    }

    // 4) Super-prefill (n=4608, win=4096 -> M=2, layer_dq INT8 halving + shared_expert_whole INT8).
    {
        std::vector<uint32_t> p(4608);
        for (size_t i = 0; i < p.size(); ++i) p[i] = uint32_t((i * 17u + (i / 23u) * 7u + 3u) % V);
        std::vector<float> lg0, lg1;
        size_t ldq0 = 0, ldq1 = 0;
        const auto t0 = run_eng(g, cfg, p, 4096, 0, true, lg0, &ldq0);
        const auto t1 = run_eng(g, cfg, p, 4096, 1, true, lg1, &ldq1);
        const float md = max_abs_diff(lg0, lg1);
        const double cs = cosine_sim(lg0, lg1);
        std::fprintf(stderr, "ds41 dense INT8 super (4608t) vs FP16: max_abs=%.4g cos=%.6f layer_dq=%zu vs %zu B tok0=%u/%u\n",
                     md, cs, ldq1, ldq0, t0.empty() ? 0u : t0[0], t1.empty() ? 0u : t1[0]);
        check(md < 0.20f && cs > 0.998 && !t0.empty() && t0[0] == t1[0],
              "dense INT8 super prefill matches FP16 (max_abs=" + std::to_string(md) +
                  ", cos=" + std::to_string(cs) + ")");
        if (ldq0 > 0) check(ldq1 > 0 && ldq1 < ldq0, "dense INT8 super prefill halves layer_dq vs FP16");
    }
    std::filesystem::remove_all(dir);

    // 5) Edge fixture: o_groups=1 + mixed F32 shared_down (regression for P0 nullptr crash in shared_sublayer).
    {
        const std::string edir = write_exl3_i8_fixture(parent_dir, "synth-ds41-exl3-i8-og1-f32sd", 16, 1, true);
        const GgufFile eg = gguf_open(edir);
        const Ds41Config ecfg = ds41_parse_config(eg);
        ds41_validate_schema(eg, ecfg);
        std::vector<uint32_t> p(384);
        for (size_t i = 0; i < p.size(); ++i) p[i] = uint32_t((i * 7u + 3u) % V);
        std::vector<float> lg0, lg1;
        const auto t0 = run_eng(eg, ecfg, p, 2048, 0, true, lg0);
        const auto t1 = run_eng(eg, ecfg, p, 2048, 1, true, lg1);
        const float md = max_abs_diff(lg0, lg1);
        const double cs = cosine_sim(lg0, lg1);
        std::fprintf(stderr, "ds41 dense INT8 og1+f32sd (384t) vs FP16: max_abs=%.4g cos=%.6f tok0=%u/%u\n",
                     md, cs, t0.empty() ? 0u : t0[0], t1.empty() ? 0u : t1[0]);
        check(md < 0.20f && cs > 0.998 && !t0.empty() && t0[0] == t1[0],
              "dense INT8 o_groups=1 + F32 shared_down regression matches FP16 (max_abs=" + std::to_string(md) +
                  ", cos=" + std::to_string(cs) + ")");
        std::filesystem::remove_all(edir);
    }

    // 6) Production 8-head/group fixture (nh=32, og=4 -> width=4096): exercises both single-chunk on-the-fly qb_i8
    //    (n=256 -> project_i8_on_the_fly_h) and multi-chunk prequant qb_i8 (n=1152 -> project_i8_prequant_h) through
    //    q16_i8 -> GroupedI8 OA -> OB, validated against an independent unfused FP32/Dual-FP16 reference (win=64).
    {
        const std::string gdir = write_exl3_i8_fixture(parent_dir, "synth-ds41-exl3-i8-h32-og4", 32, 4, false);
        const GgufFile gg = gguf_open(gdir);
        const Ds41Config gcfg = ds41_parse_config(gg);
        ds41_validate_schema(gg, gcfg);
        auto check_prod_og4 = [&](int ntok, const char * tag) {
            std::vector<uint32_t> p(static_cast<size_t>(ntok));
            for (size_t i = 0; i < p.size(); ++i) p[i] = uint32_t((i * 23u + (i / 11u) * 7u + 3u) % V);
            std::vector<float> lg_ref, lg0, lg1;
            const auto tref = run_eng(gg, gcfg, p, 64, 0, true, lg_ref);
            const auto t0 = run_eng(gg, gcfg, p, 2048, 0, true, lg0);
            const auto t1 = run_eng(gg, gcfg, p, 2048, 1, true, lg1);
            const float md0 = max_abs_diff(lg_ref, lg0), md1 = max_abs_diff(lg_ref, lg1);
            const double cs0 = cosine_sim(lg_ref, lg0), cs1 = cosine_sim(lg_ref, lg1);
            std::fprintf(stderr,
                         "ds41 dense INT8 nh=32 og=4 %s (%dt) vs unfused-ref: q16_fp8(max=%.4g cos=%.6f) "
                         "q16_i8(max=%.4g cos=%.6f) tok0=%u/%u/%u\n",
                         tag, ntok, md0, cs0, md1, cs1,
                         tref.empty() ? 0u : tref[0], t0.empty() ? 0u : t0[0], t1.empty() ? 0u : t1[0]);
            check(md0 < 0.20f && cs0 > 0.998 && !tref.empty() && tref[0] == t0[0],
                  std::string("dense INT8 nh=32 og=4 q16_fp8 vs unfused-ref (") + tag + ")");
            check(md1 < 0.20f && cs1 > 0.998 && !tref.empty() && tref[0] == t1[0],
                  std::string("dense INT8 nh=32 og=4 q16_i8 vs unfused-ref (") + tag + ")");
        };
        check_prod_og4(256, "on-the-fly-h");
        check_prod_og4(1152, "prequant-h");
        std::filesystem::remove_all(gdir);
    }
}

void test_gguf_slab_dense_int8_parity(const std::string &iq_path) {
    const GgufFile base = gguf_open(iq_path);
    const Ds41Config cfg = ds41_parse_config(base);
    struct Raw { std::string name; std::vector<uint64_t> ne; std::vector<char> data; };
    std::vector<Raw> raws;
    // Replace eligible dense weights on layer 0 (cols % 256 == 0, rows % 16 == 0) with Q4_K (Slab INT8 path).
    for (const char *suffix : {"attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight", "attn_output_b.weight",
                               "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
        const std::string name = std::string("blk.0.") + suffix;
        const auto it = base.tensors.find(name);
        if (it == base.tensors.end() || !gguf_is_matrix(it->second)) continue;
        const int cols = int(it->second.ne[0]);
        const int rows = int(it->second.ne[1]);
        if ((cols % 256) != 0 || (rows % 16) != 0) continue;
        raws.push_back({name, it->second.ne, make_q4k_bytes(rows, cols, uint32_t(700 + raws.size() * 13))});
    }
    check(!raws.empty(), "GGUF Slab INT8 test found eligible dense tensors to rewrite as Q4_K");
    const std::string shard_path = iq_path + ".dense-q4k-slab.gguf";
    struct Rm { std::string p; ~Rm() { if (!p.empty()) std::remove(p.c_str()); } } rm{shard_path};
    {
        std::string hdr = "GGUF";
        auto put32 = [&](uint32_t v) { hdr.append(reinterpret_cast<const char *>(&v), 4); };
        auto put64 = [&](uint64_t v) { hdr.append(reinterpret_cast<const char *>(&v), 8); };
        put32(3u); put64(raws.size()); put64(0u);
        uint64_t off = 0;
        std::vector<uint64_t> offs;
        for (const auto &rt : raws) {
            off = (off + 31u) & ~uint64_t(31u);
            offs.push_back(off);
            put64(rt.name.size()); hdr.append(rt.name);
            put32(uint32_t(rt.ne.size()));
            for (uint64_t d : rt.ne) put64(d);
            put32(GGML_Q4_K); put64(off);
            off += rt.data.size();
        }
        hdr.resize((hdr.size() + 31u) & ~size_t(31u), '\0');
        std::ofstream out(shard_path, std::ios::binary | std::ios::trunc);
        out.write(hdr.data(), std::streamsize(hdr.size()));
        uint64_t cur = 0;
        for (size_t i = 0; i < raws.size(); ++i) {
            while (cur < offs[i]) { out.put('\0'); ++cur; }
            out.write(raws[i].data.data(), std::streamsize(raws[i].data.size()));
            cur += raws[i].data.size();
        }
    }
    const GgufFile shard_g = gguf_open_shard(shard_path);
    GgufFile g = base;
    for (const auto &rt : raws) {
        GgufTensor t = shard_g.tensors.at(rt.name);
        t.file = shard_path;
        g.tensors.at(rt.name) = std::move(t);
    }

    const uint32_t ctx = 512, V = uint32_t(cfg.vocab);
    std::vector<uint32_t> p(256);
    for (size_t i = 0; i < p.size(); ++i) p[i] = uint32_t((i * 5u + 3u) % V);
    auto run_slab = [&](int i8_opt, std::vector<float> &lg_out) {
        auto eng = make_ds41_engine(g, cfg, ctx, {0, uint32_t(cfg.n_layer)}, {}, 0, /*reference_quant=*/true,
                                    0, nullptr, false, 0, "", false, i8_opt);
        eng->set_ignore_eos(true);
        ds41_set_prefill_window(*eng, 256);
        auto &ds = static_cast<Ds41Cuda &>(*eng);
        if (i8_opt < 0) {
            check(ds.i8_gemm == nullptr, "GGUF Q4_K dense weight keeps Int8Gemm OFF by default in auto mode");
        }
        if (i8_opt == 1) {
            check(ds.i8_gemm != nullptr && ds.dense_i8_path(ds.local[0].qa.mat) == Ds41DenseI8Path::Slab,
                  "GGUF Q4_K dense weight selects Ds41DenseI8Path::Slab");
        }
        eng->chunked_prefill()->spec_prefill_begin(p, 4, -1);
        while (eng->chunked_prefill()->spec_prefill_step()) {}
        check(eng->first_logits(lg_out), "GGUF Slab INT8: first_logits ready");
        while (eng->spec_advance()) {}
        return eng->spec_finish(nullptr);
    };
    std::vector<float> lg_auto, lg0, lg1;
    const auto t_auto = run_slab(-1, lg_auto);
    const auto t0 = run_slab(0, lg0);
    const auto t1 = run_slab(1, lg1);
    check(t_auto == t0 && std::memcmp(lg_auto.data(), lg0.data(), size_t(V) * sizeof(float)) == 0,
          "GGUF Q4_K auto mode matches --prefill-int8 off bit-for-bit");
    const float md = max_abs_diff(lg0, lg1);
    const double cs = cosine_sim(lg0, lg1);
    std::fprintf(stderr, "ds41 dense INT8 GGUF Q4_K Slab (256t) vs FP16: max_abs=%.4g cos=%.6f tok0=%u/%u\n",
                 md, cs, t0.empty() ? 0u : t0[0], t1.empty() ? 0u : t1[0]);
    check(md < 0.20f && cs > 0.998 && !t0.empty() && t0[0] == t1[0],
          "GGUF Q4_K Slab dense INT8 prefill matches FP16 (max_abs=" + std::to_string(md) +
              ", cos=" + std::to_string(cs) + ")");
}
}  // namespace

int ds41_cuda_int8_tests(const std::string &iq_path) {
    g_i8_failures = 0;
    if (!tqllm_cuda::Int8Gemm::supported()) return 0;
    test_exl3_direct_and_edge_cases(std::filesystem::path(iq_path).parent_path().string());
    test_gguf_slab_dense_int8_parity(iq_path);
    std::puts("ds41 test: dense INT8 prefill parity OK");
    return g_i8_failures;
}
