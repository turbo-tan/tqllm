// DeepSeek-V4.1 FITQ 2.0 end-to-end CUDA parity tests:
// - FITQ 2.0 manifest, int8row embed, packedrow Engram, plain8 head, mixed dense codes + unsliced wo_a
// - Fused gate_up + down routed experts with mixed fq2p5/fq3p5 padded slots + shared in_signs
// - Chunked vs layer-major prefill, bounded-bank eviction, speculative verify (n=4), and 2-GPU layer split
// - Graph-eligible FITQ 2.0 decode graphs, partial-VRAM HostTier GPU transient scratch A8 dedup (scr_a8),
//   and HostTier CPU lane (cpu_fitq2 mixed padded slots) graphed decode + verify
// - Embedded BF16 DSpark MTP drafter on both GPU BF16 and CPU BF16->Q8_0 offload
// Part of test-ds41-cuda-parity.
#include "device_caps.hpp"
#include "ds41_config.hpp"
#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"
#include "engine.hpp"
#include "fitq_mat.hpp"
#include "gguf.hpp"
#include "hf_test_util.hpp"
#include "tqllm/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

using namespace tqllm;

int ds41_check_verify_parity(const tqllm::GgufFile &gx, const tqllm::Ds41Config &cfg_x, uint32_t ctx,
                             const std::vector<uint32_t> &prompt, int mt, const char *label);

namespace {

int g_fitq2_failures = 0;

void check(bool ok, const std::string &what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_fitq2_failures;
    }
}

void attach_fitq2_host_tier_cpu(Ds41Cuda &ds, const GgufFile &g, const Ds41Config &cfg, size_t blocks_per_layer,
                                bool compact = false) {
    const size_t slot_b = ds.max_layer_slot_bytes;
    const size_t chunk_b = size_t(cfg.n_layer) * blocks_per_layer * slot_b;
    char *tm = nullptr;
    struct PinFree { char **p; ~PinFree() { if (p && *p) cudaFreeHost(*p); } } guard{&tm};
    ds41_check(cudaMallocHost(reinterpret_cast<void **>(&tm), chunk_b), "allocating FITQ2 HostExpertTier");
    static const char *kP[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    auto sized_copy = ds.layer_sized;
    auto load_fn = [&g, pp = slot_b / 3u, compact, sized_copy](int l, int e, char *dst) {
        const std::string pref = "blk." + std::to_string(l) + ".";
        const auto &sz = (compact && size_t(l) < sized_copy.size()) ? sized_copy[size_t(l)] : nullptr;
        size_t off = 0;
        for (int p = 0; p < 3; ++p) {
            const size_t pb = sz ? size_t(sz->of(e)[size_t(p)]) : pp;
            g.tensors.at(pref + kP[p]).read_slice_body(uint64_t(e), dst + off, pb, false);
            off += pb;
        }
    };
    ds.host_tier = std::make_unique<HostExpertTier>(
        cfg.n_layer, cfg.n_experts, ds.layer_slot_bytes, nullptr, 0,
        load_fn, 1, chunk_b, 1, 0, std::vector<int>{}, 1.0, 0,
        compact ? ds.layer_sized : std::vector<std::shared_ptr<const SizedSlots>>{});
    ds.host_tier->attach(0, tm);
    tm = nullptr;  // owned by Ds41Cuda::~Ds41Cuda() via free_host_tier_chunk()
    if (compact) ds.bank->set_compact_host_blocks(true);
    ds.bank->set_host_tier(ds.host_tier.get(), /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true);
    ds.host_tier_enabled_in_bank = true;
    const size_t mt = size_t(std::min(ds.chunk, HostTierCpuExec::kMaxTokens)), ma = mt * size_t(cfg.n_experts_used);
    ds.pinned_cpu_x = ds.alloc_host<__half>(mt * size_t(cfg.hidden));
    ds.pinned_cpu_out = ds.alloc_host<uint16_t>(ma * size_t(cfg.hidden));
    ds.pinned_cpu_asg = ds.alloc_host<int>(ma);
    ds.pinned_scr_ids = ds.alloc_host<int>(Ds41Cuda::kDs41ScrIdsCap);
    ds.dev_scr_ids = ds.alloc<int>(Ds41Cuda::kDs41ScrIdsCap);
    ds.cpu_out_dev_b = ds.alloc<__nv_bfloat16>(ma * size_t(cfg.hidden));
    ds.cpu_asg_dev_ids = ds.alloc<int>(ma);
    ds.cpu_x_f32.resize(mt * size_t(cfg.hidden));
    ds.cpu_exec = std::make_unique<HostTierCpuExec>(cfg.hidden, cfg.ff_exp, 2);
    ds.layer_cpu_desc.resize(size_t(cfg.n_layer));
    ds.layer_cpu_eligible.assign(size_t(cfg.n_layer), 1u);
    ds.layer_cpu_cost.assign(size_t(cfg.n_layer), HostTierCpuTiming{0.0001, 0.00001, 4});
    for (int l = 0; l < cfg.n_layer; ++l) {
        auto &d = ds.layer_cpu_desc[size_t(l)];
        d.gate_type = d.up_type = d.down_type = GGML_FITQ2_EXPS;
        d.swiglu_limit = cfg.swiglu_clamp_exp[l];
        d.piece[0] = d.piece[2] = d.piece[4] = slot_b / 3u;
        if (compact && size_t(l) < ds.layer_sized.size()) d.compact_sized = ds.layer_sized[size_t(l)];
    }
    ds.pcie_h2d_gbps = 4.0;
    ds.host_ddr_gbps = 50.0;
    ds.disk_gbps = 4.0;
    ds.cpu_lane_calibrated = true;
}

std::string write_synth_fitq2_target_folder(const std::string &parent_dir, bool graph_eligible = false,
                                            uint64_t experts_override = 0, const char *sub_tag = nullptr,
                                            bool with_dspark = true, uint64_t hf_dim = 128) {
    namespace fs = std::filesystem;
    using ST = tqllm_test::SafetensorEntry;
    const std::string name = sub_tag ? std::string(sub_tag)
                                     : (graph_eligible ? "synth-ds41-fitq2-graph" : "synth-ds41-fitq2");
    const fs::path dir = fs::path(parent_dir) / name;
    fs::remove_all(dir);
    fs::create_directories(dir);

    const uint64_t L = graph_eligible ? 2 : 4;
    const uint64_t H = hf_dim, F = hf_dim, V = 128, qr = 128, og = 2, orank = 128, hc = 4, edim = 32;
    const uint64_t nh = graph_eligible ? 16 : 4;
    const uint64_t D = graph_eligible ? 512 : 128;
    const uint64_t rd = graph_eligible ? 64 : 32;
    const uint64_t E = experts_override ? experts_override : (graph_eligible ? 4 : 8);
    const uint64_t ih = graph_eligible ? 32 : 4;
    const uint64_t idim = graph_eligible ? 128 : 32;
    const uint64_t swa_w = graph_eligible ? 128 : 32;
    const uint64_t idx_topk = graph_eligible ? 16 : 8;
    const uint64_t cblk = graph_eligible ? 8 : 4;
    const uint64_t ds_L = 2, ds_E = 4, ds_rank = 64;

    {
        std::ofstream cfg(dir / "config.json");
        cfg << R"({"architectures":["DeepseekV41ForCausalLM"],"vocab_size":)" << V
            << R"(,"hidden_size":)" << H << R"(,"num_hidden_layers":)" << L
            << R"(,"num_attention_heads":)" << nh << R"(,"head_dim":)" << D
            << R"(,"qk_rope_head_dim":)" << rd << R"(,"q_lora_rank":)" << qr
            << R"(,"o_groups":)" << og << R"(,"o_lora_rank":)" << orank
            << R"(,"sliding_window":)" << swa_w << R"(,"max_position_embeddings":4096)"
            << R"(,"rope_theta":10000,"compress_rope_theta":100000,"rms_norm_eps":1e-6)"
            << R"(,"hc_mult":)" << hc << R"(,"hc_sinkhorn_iters":10,"hc_eps":1e-6)"
            << R"(,"n_routed_experts":)" << E << R"(,"num_experts_per_tok":2,"n_shared_experts":1)"
            << R"(,"moe_intermediate_size":)" << F << R"(,"routed_scaling_factor":1.0,"norm_topk_prob":true,"swiglu_limit":10.0)"
            << R"(,"index_n_heads":)" << ih << R"(,"index_head_dim":)" << idim
            << R"(,"index_topk":)" << idx_topk << R"(,"candidate_block_size":)" << cblk
            << R"(,"candidate_topk_blocks":8,"candidate_source_layer_id":0)"
            << (graph_eligible ? R"(,"compress_ratios":[2,0],"kv_source_layer_ids":[0],"index_source_layer_ids":[0])"
                               : R"(,"compress_ratios":[2,0,2,0],"kv_source_layer_ids":[0,2],"index_source_layer_ids":[0,2])")
            << R"(,"engram_layer_ids":[1],"engram_max_ngram_size":3,"engram_n_heads":2,"engram_head_dim":)" << edim
            << R"(,"engram_pad_token_id":2,"engram_vocab_size":16,"bos_token_id":0,"eos_token_id":1,"pad_token_id":2)";
        if (with_dspark) {
            cfg << R"(,"num_nextn_predict_layers":)" << ds_L
                << R"(,"dspark_n_routed_experts":)" << ds_E
                << R"(,"dspark_num_experts_per_tok":2,"dspark_block_size":4)"
                << R"(,"dspark_markov_rank":)" << ds_rank
                << R"(,"dspark_noise_token_id":2,"dspark_target_layer_ids":[0,1])";
        }
        cfg << "}";
        std::string vocab = R"({"a":3,"b":4)";
        for (uint64_t i = 5; i < V; ++i) vocab += ",\"t" + std::to_string(i) + "\":" + std::to_string(i);
        vocab += "}";
        std::ofstream(dir / "tokenizer.json") << R"({"model":{"vocab":)" << vocab
            << R"(,"merges":["a b"]},"added_tokens":[{"id":0,"content":"<bos>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<pad>","special":true}]})";
        std::ofstream(dir / "tokenizer_config.json") << R"({"bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>"})";
    }

    std::map<std::string, ST> ts;
    std::string man_tensors;
    auto push_man = [&](const std::string &key, const std::string &body) {
        if (!man_tensors.empty()) man_tensors += ",";
        man_tensors += "\"" + key + "\":" + body;
    };
    auto make_u32_rand = [](const std::vector<uint64_t> &shape, uint32_t seed) -> ST {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        std::vector<char> b(size_t(n * 4u));
        uint32_t s = seed;
        for (uint64_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            std::memcpy(b.data() + i * 4u, &s, 4u);
        }
        return {"U32", shape, std::move(b)};
    };
    auto make_u8_rand = [](const std::vector<uint64_t> &shape, uint32_t seed) -> ST {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        std::vector<char> b(static_cast<size_t>(n));
        uint32_t s = seed;
        for (uint64_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            b[size_t(i)] = char(uint8_t((s >> 24) & 0xffu));
        }
        return {"U8", shape, std::move(b)};
    };
    auto make_f32_pos = [](uint64_t rows, uint32_t seed, float lo_v, float span_v) -> ST {
        std::vector<char> b(size_t(rows * 4u));
        uint32_t s = seed;
        for (uint64_t i = 0; i < rows; ++i) {
            s = s * 1664525u + 1013904223u;
            const float v = lo_v + span_v * float(s & 0xffffu) / 65535.0f;
            std::memcpy(b.data() + i * 4u, &v, 4u);
        }
        return {"F32", {rows}, std::move(b)};
    };
    auto make_f16_pos = [](uint64_t rows, uint32_t seed, float lo_v, float span_v) -> ST {
        std::vector<char> b(size_t(rows * 2u));
        uint32_t s = seed;
        for (uint64_t i = 0; i < rows; ++i) {
            s = s * 1664525u + 1013904223u;
            const uint16_t h = tqllm_test::f32_to_f16_bits(lo_v + span_v * float(s & 0xffffu) / 65535.0f);
            std::memcpy(b.data() + i * 2u, &h, 2u);
        }
        return {"F16", {rows}, std::move(b)};
    };

    auto add_sign = [&](const std::string &sname, uint64_t n, uint32_t seed) {
        const std::string bk = sname + ".bits";
        ts[bk] = make_u32_rand({n / 32u}, seed);
        push_man(sname, "{\"kind\":\"signs\",\"block\":128,\"n\":" + std::to_string(n) +
                            ",\"parts\":{\"bits\":\"" + bk + "\"}}");
    };
    auto add_packed = [&](const std::string &mname, const char *code_str, uint8_t code_id,
                          uint64_t rows, uint64_t cols, uint64_t rot_out, const std::string &sign_in,
                          float unit, uint32_t seed, float s_lo = 0.008f, float s_span = 0.012f) {
        const uint32_t tb = fitq_tile_bytes(code_id);
        const std::string sk = mname + ".streams";
        const std::string rk = mname + ".s_row";
        const std::string ok = mname + ".out_signs";
        ts[sk] = make_u32_rand({cols / 16u, rows / 16u, uint64_t(tb / 4u)}, seed + 1);
        ts[rk] = make_f32_pos(rows, seed + 2, s_lo, s_span);
        std::string parts = "\"streams\":\"" + sk + "\",\"s_row\":\"" + rk + "\"";
        if (rot_out > 1) {
            ts[ok] = make_u32_rand({rows / 32u}, seed + 3);
            parts += ",\"out_signs\":\"" + ok + "\"";
        }
        push_man(mname, "{\"kind\":\"packed\",\"code\":\"" + std::string(code_str) + "\",\"shape\":[" +
                            std::to_string(rows) + "," + std::to_string(cols) +
                            "],\"rot_in\":128,\"rot_out\":" + std::to_string(rot_out) +
                            ",\"unit\":" + std::to_string(unit) + ",\"sign_in\":\"" + sign_in +
                            "\",\"parts\":{" + parts + "}}");
    };
    auto add_plain8 = [&](const std::string &mname, uint64_t rows, uint64_t cols,
                          uint64_t rot_in, uint64_t rot_out, const std::string &sign_in,
                          uint32_t seed, float s_lo = 0.001f, float s_span = 0.002f) {
        const std::string uk = mname + ".u8";
        const std::string rk = mname + ".s_row";
        const std::string ok = mname + ".out_signs";
        ts[uk] = make_u8_rand({rows, cols}, seed + 1);
        ts[rk] = make_f32_pos(rows, seed + 2, s_lo, s_span);
        std::string parts = "\"u8\":\"" + uk + "\",\"s_row\":\"" + rk + "\"";
        if (rot_out > 1) {
            ts[ok] = make_u32_rand({rows / 32u}, seed + 3);
            parts += ",\"out_signs\":\"" + ok + "\"";
        }
        std::string body = "{\"kind\":\"plain8\",\"shape\":[" + std::to_string(rows) + "," + std::to_string(cols) +
                           "],\"rot_in\":" + std::to_string(rot_in) + ",\"rot_out\":" + std::to_string(rot_out);
        if (rot_in > 1) body += ",\"sign_in\":\"" + sign_in + "\"";
        body += ",\"parts\":{" + parts + "}}";
        push_man(mname, body);
    };

    // Global tensors: int8row embed, BF16 norm, plain8 head (rot_in=128, rot_out=1).
    {
        ts["embed.weight.u8"] = make_u8_rand({V, H}, 101);
        ts["embed.weight.scale"] = make_f16_pos(V, 102, 0.002f, 0.003f);
        push_man("embed.weight", "{\"kind\":\"int8row\",\"shape\":[" + std::to_string(V) + "," + std::to_string(H) +
                                     "],\"parts\":{\"u8\":\"embed.weight.u8\",\"scale\":\"embed.weight.scale\"}}");
        ts["norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, 103, 0.05f, 1.0f)};
        add_sign("G.in.head", H, 104);
        add_plain8("head.weight", V, H, 128, 1, "G.in.head", 105, 0.001f, 0.002f);
    }

    for (uint64_t l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const std::string lp = "L" + std::to_string(l) + ".";
        const uint32_t s0 = uint32_t(300 + l * 200);
        ts[p + "attn_norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, s0 + 1, 0.05f, 1.0f)};
        ts[p + "ffn_norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, s0 + 2, 0.05f, 1.0f)};
        add_sign(lp + "in.h", H, s0 + 3);
        add_sign(lp + "in.qr", qr, s0 + 4);
        add_sign(lp + "in.woa", (nh * D) / og, s0 + 5);
        add_sign(lp + "in.wob", og * orank, s0 + 6);
        add_sign(lp + "in.f", F, s0 + 7);
        add_sign(lp + "in.exps", H, s0 + 8);

        add_packed(p + "attn.wq_a.weight", "fq4", kFitqCodeFq4, qr, H, 128, lp + "in.h", 0.12f, s0 + 10);
        ts[p + "attn.q_norm.weight"] = {"BF16", {qr}, tqllm_test::bf16_rand_bytes(qr, s0 + 11, 0.05f, 1.0f)};
        add_packed(p + "attn.wq_b.weight", "fq6", kFitqCodeFq6, nh * D, qr, 128, lp + "in.qr", 0.035f, s0 + 12);
        if (D >= 256)
            add_packed(p + "attn.wkv.weight", "fq6", kFitqCodeFq6, D, H, 128, lp + "in.h", 0.035f, s0 + 13);
        else
            add_plain8(p + "attn.wkv.weight", D, H, 128, 1, lp + "in.h", s0 + 13);
        ts[p + "attn.kv_norm.weight"] = {"BF16", {D}, tqllm_test::bf16_rand_bytes(D, s0 + 14, 0.05f, 1.0f)};
        ts[p + "attn.attn_sink"] = {"F32", {nh}, tqllm_test::f32_rand_bytes(nh, s0 + 15, 0.1f)};
        // Unsliced grouped attn.wo_a.weight exercises fitq::slice_fitq2_dense_rows in ds41_load_matrix.
        add_packed(p + "attn.wo_a.weight", "fq6", kFitqCodeFq6, og * orank, (nh * D) / og, 128, lp + "in.woa", 0.035f, s0 + 16);
        add_packed(p + "attn.wo_b.weight", "fq6", kFitqCodeFq6, H, og * orank, 128, lp + "in.wob", 0.035f, s0 + 17);

        for (const char *k : {"attn", "ffn"}) {
            const uint64_t mix = (2 + hc) * hc;
            const uint32_t ks = s0 + (std::strcmp(k, "attn") == 0 ? 20u : 25u);
            ts[p + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, tqllm_test::f32_rand_bytes(mix * hc * H, ks, 0.02f)};
            ts[p + "hc_" + k + "_base"] = {"F32", {mix}, tqllm_test::f32_rand_bytes(mix, ks + 1, 0.05f)};
            ts[p + "hc_" + k + "_scale"] = {"F32", {3}, tqllm_test::f32_rand_bytes(3, ks + 2, 0.02f, 0.1f)};
        }

        if (l == 0 || l == 2) {
            if (D >= 256) {
                add_sign(lp + "in.d", D, s0 + 30);
                add_packed(p + "attn.compressor.wkv.weight", "fq6", kFitqCodeFq6, D, H, 128, lp + "in.h", 0.035f, s0 + 31);
                add_packed(p + "attn.compressor.wgate.weight", "fq6", kFitqCodeFq6, D, H, 128, lp + "in.h", 0.035f, s0 + 32);
                add_packed(p + "attn.indexer.wk.weight", "fq2p5", kFitqCodeFq2p5, idim, D, 128, lp + "in.d", 0.13025466f, s0 + 33);
            } else {
                add_plain8(p + "attn.compressor.wkv.weight", D, H, 128, 1, lp + "in.h", s0 + 31);
                add_plain8(p + "attn.compressor.wgate.weight", D, H, 128, 1, lp + "in.h", s0 + 32);
                ts[p + "attn.indexer.wk.weight"] = {"F16", {idim, D}, tqllm_test::f16_rand_bytes(idim * D, s0 + 33, 0.1f)};
            }
            ts[p + "attn.compressor.norm.weight"] = {"BF16", {D}, tqllm_test::bf16_rand_bytes(D, s0 + 34, 0.05f, 1.0f)};
            ts[p + "attn.indexer.k_norm.weight"] = {"BF16", {idim}, tqllm_test::bf16_rand_bytes(idim, s0 + 35, 0.05f, 1.0f)};
            add_packed(p + "attn.indexer.wq_b.weight", "fq4", kFitqCodeFq4, ih * idim, qr, 128, lp + "in.qr", 0.12f, s0 + 36);
            ts[p + "attn.indexer.weights_proj.weight"] = {"F16", {ih, H}, tqllm_test::f16_rand_bytes(ih * H, s0 + 37, 0.1f)};
        }

        if (l == 1) {
            const uint64_t erows = 17 + 19 + 23 + 29;
            const uint32_t rw = fitq2_row_words(kFitqCodeFq6, uint32_t(edim));
            ts[p + "engram.embed.weight.streams"] = make_u32_rand({erows, uint64_t(rw)}, s0 + 40);
            ts[p + "engram.embed.weight.scale"] = make_f16_pos(erows, s0 + 41, 0.003f, 0.004f);
            push_man(p + "engram.embed.weight",
                     "{\"kind\":\"packedrow\",\"code\":\"fq6\",\"shape\":[" + std::to_string(erows) + "," +
                         std::to_string(edim) + "],\"unit\":0.035497755,\"parts\":{\"streams\":\"" + p +
                         "engram.embed.weight.streams\",\"scale\":\"" + p + "engram.embed.weight.scale\"}}");
            add_sign(lp + "in.engram", 4 * edim, s0 + 42);
            add_packed(p + "engram.wkv.weight", "fq4", kFitqCodeFq4, H * (hc + 1), 4 * edim, 128, lp + "in.engram", 0.12f, s0 + 43);
            ts[p + "engram.k_weight"] = {"F32", {hc, H}, tqllm_test::f32_rand_bytes(hc * H, s0 + 44, 0.2f)};
            ts[p + "engram.q_weight"] = {"F32", {hc, H}, tqllm_test::f32_rand_bytes(hc * H, s0 + 45, 0.2f)};
        }

        ts[p + "ffn.gate.weight"] = {"F16", {E, H}, tqllm_test::f16_rand_bytes(E * H, s0 + 50, 0.15f)};
        ts[p + "ffn.gate.bias"] = {"F32", {E}, tqllm_test::f32_rand_bytes(E, s0 + 51, 0.05f)};
        add_packed(p + "ffn.shared_experts.w1.weight", "fq4", kFitqCodeFq4, F, H, 128, lp + "in.h", 0.12f, s0 + 52);
        add_packed(p + "ffn.shared_experts.w3.weight", "fq4", kFitqCodeFq4, F, H, 128, lp + "in.h", 0.12f, s0 + 53);
        add_packed(p + "ffn.shared_experts.w2.weight", "fq4", kFitqCodeFq4, H, F, 128, lp + "in.f", 0.12f, s0 + 54);

        // Fused gate_up + down routed experts with mixed fq2p5 / fq3p5 codes and shared gate_up sign_in.
        for (uint64_t e = 0; e < E; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            const bool is_2p5 = (e % 2u) == 0u;
            const char *cstr = is_2p5 ? "fq2p5" : "fq3p5";
            const uint8_t cid = is_2p5 ? kFitqCodeFq2p5 : kFitqCodeFq3p5;
            const float cunit = is_2p5 ? 0.130254656f : 0.145464778f;
            add_packed(ep + "gate_up.weight", cstr, cid, 2 * F, H, 128, lp + "in.exps", cunit,
                       s0 + 60 + uint32_t(e * 4));
            const std::string dn_s = lp + "in.dn." + std::to_string(e);
            add_sign(dn_s, F, s0 + 61 + uint32_t(e * 4));
            add_packed(ep + "down.weight", cstr, cid, H, F, 128, dn_s, cunit, s0 + 62 + uint32_t(e * 4));
        }
    }

    if (with_dspark) {
        const uint32_t ds0 = 8000;
        ts["mtp.0.main_proj.weight"] = {"BF16", {H, 2 * H}, tqllm_test::bf16_rand_bytes(H * 2 * H, ds0 + 1, 0.08f)};
        ts["mtp.0.main_norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, ds0 + 2, 0.05f, 1.0f)};
        for (uint64_t ml = 0; ml < ds_L; ++ml) {
            const std::string mp = "mtp." + std::to_string(ml) + ".";
            const uint32_t ms = ds0 + 100 + uint32_t(ml * 200);
            ts[mp + "attn_norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, ms + 1, 0.05f, 1.0f)};
            ts[mp + "ffn_norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, ms + 2, 0.05f, 1.0f)};
            ts[mp + "attn.wq_a.weight"] = {"BF16", {qr, H}, tqllm_test::bf16_rand_bytes(qr * H, ms + 3, 0.08f)};
            ts[mp + "attn.q_norm.weight"] = {"BF16", {qr}, tqllm_test::bf16_rand_bytes(qr, ms + 4, 0.05f, 1.0f)};
            ts[mp + "attn.wq_b.weight"] = {"BF16", {nh * D, qr}, tqllm_test::bf16_rand_bytes(nh * D * qr, ms + 5, 0.08f)};
            ts[mp + "attn.wkv.weight"] = {"BF16", {D, H}, tqllm_test::bf16_rand_bytes(D * H, ms + 6, 0.08f)};
            ts[mp + "attn.kv_norm.weight"] = {"BF16", {D}, tqllm_test::bf16_rand_bytes(D, ms + 7, 0.05f, 1.0f)};
            ts[mp + "attn.attn_sink"] = {"F32", {nh}, tqllm_test::f32_rand_bytes(nh, ms + 8, 0.1f)};
            ts[mp + "attn.wo_a.weight"] = {"BF16", {og * orank, (nh * D) / og},
                                           tqllm_test::bf16_rand_bytes(og * orank * (nh * D) / og, ms + 9, 0.08f)};
            ts[mp + "attn.wo_b.weight"] = {"BF16", {H, og * orank}, tqllm_test::bf16_rand_bytes(H * og * orank, ms + 10, 0.08f)};
            for (const char *k : {"attn", "ffn"}) {
                const uint64_t mix = (2 + hc) * hc;
                const uint32_t ks = ms + (std::strcmp(k, "attn") == 0 ? 20u : 25u);
                ts[mp + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, tqllm_test::f32_rand_bytes(mix * hc * H, ks, 0.02f)};
                ts[mp + "hc_" + k + "_base"] = {"F32", {mix}, tqllm_test::f32_rand_bytes(mix, ks + 1, 0.05f)};
                ts[mp + "hc_" + k + "_scale"] = {"F32", {3}, tqllm_test::f32_rand_bytes(3, ks + 2, 0.02f, 0.1f)};
            }
            ts[mp + "ffn.gate.weight"] = {"BF16", {ds_E, H}, tqllm_test::bf16_rand_bytes(ds_E * H, ms + 30, 0.12f)};
            ts[mp + "ffn.gate.bias"] = {"F32", {ds_E}, tqllm_test::f32_rand_bytes(ds_E, ms + 31, 0.05f)};
            ts[mp + "ffn.shared_experts.w1.weight"] = {"BF16", {F, H}, tqllm_test::bf16_rand_bytes(F * H, ms + 32, 0.08f)};
            ts[mp + "ffn.shared_experts.w3.weight"] = {"BF16", {F, H}, tqllm_test::bf16_rand_bytes(F * H, ms + 33, 0.08f)};
            ts[mp + "ffn.shared_experts.w2.weight"] = {"BF16", {H, F}, tqllm_test::bf16_rand_bytes(H * F, ms + 34, 0.08f)};
            for (uint64_t e = 0; e < ds_E; ++e) {
                const std::string ep = mp + "ffn.experts." + std::to_string(e) + ".";
                ts[ep + "w1.weight"] = {"BF16", {F, H}, tqllm_test::bf16_rand_bytes(F * H, ms + 40 + uint32_t(e * 3), 0.08f)};
                ts[ep + "w3.weight"] = {"BF16", {F, H}, tqllm_test::bf16_rand_bytes(F * H, ms + 41 + uint32_t(e * 3), 0.08f)};
                ts[ep + "w2.weight"] = {"BF16", {H, F}, tqllm_test::bf16_rand_bytes(H * F, ms + 42 + uint32_t(e * 3), 0.08f)};
            }
        }
        const std::string last = "mtp." + std::to_string(ds_L - 1) + ".";
        ts[last + "norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, ds0 + 901, 0.05f, 1.0f)};
        ts[last + "markov_head.embed.weight"] = {"BF16", {V, ds_rank}, tqllm_test::bf16_rand_bytes(V * ds_rank, ds0 + 902, 0.08f)};
        ts[last + "markov_head.head.weight"] = {"BF16", {V, ds_rank}, tqllm_test::bf16_rand_bytes(V * ds_rank, ds0 + 903, 0.08f)};
        ts[last + "confidence_head.proj.weight"] = {"BF16", {1, H + ds_rank},
                                                    tqllm_test::bf16_rand_bytes(H + ds_rank, ds0 + 904, 0.08f)};
    }

    tqllm_test::write_safetensors(dir / "model.safetensors", ts);
    std::ofstream(dir / "fitq_manifest.json")
        << "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
           "\"meta\":{\"names\":{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"},\"partial\":null},"
           "\"tensors\":{"
        << man_tensors << "}}";
    return dir.string();
}

void test_fitq2_target_end_to_end(const std::string &parent_dir) {
    if (!device_caps(0).mma_m16n8) return;
    const std::string fdir = write_synth_fitq2_target_folder(parent_dir, /*graph_eligible=*/false,
                                                             /*experts_override=*/8, "synth-ds41-fitq2",
                                                             /*with_dspark=*/true);
    const GgufFile g = gguf_open(fdir);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);
    check(g.tensors.at("token_embd.weight").type == GGML_F32, "FITQ2 int8row embed decoded to GGML_F32");
    check(g.tensors.at("output.weight").type == GGML_FITQ2_PLAIN8, "FITQ2 plain8 head mapped to GGML_FITQ2_PLAIN8");
    check(g.tensors.at("blk.0.ffn_gate_exps.weight").type == GGML_FITQ2_EXPS, "FITQ2 routed experts mapped to GGML_FITQ2_EXPS");
    check(g.has("tqllm.a8.blk.0.gate_input"), "FITQ2 shared gate_up in_signs published tqllm.a8.blk.0.gate_input");

    const uint32_t ctx = 512, V = uint32_t(cfg.vocab);
    const LayerRange full{0, uint32_t(cfg.n_layer)};
    std::vector<uint32_t> short_p(20), long_p(140);
    for (size_t i = 0; i < short_p.size(); ++i) short_p[i] = uint32_t((i * 5 + 3) % V);
    for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = uint32_t((i * 7 + (i / 13) * 3 + 3) % V);

    // 1) Chunked prefill (pf_window=0) vs layer-major prefill (pf_window=128) + A8 workspace invariants.
    std::vector<float> lg_chunk, lg_lm;
    std::vector<uint32_t> tok_short, tok_long_chunk, tok_long_lm;
    {
        auto eng_chunk = make_ds41_engine(g, cfg, ctx, full, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        auto &dsc = static_cast<Ds41Cuda &>(*eng_chunk);
        check(dsc.a8_dense_ws != nullptr && dsc.a8_shared_act_buf != nullptr && dsc.a8_exp_fmt != nullptr,
              "FITQ2 engine preallocates dense + expert A8 workspaces");
        check(dsc.moe_a8_in_desc.size() == size_t(cfg.n_layer) && dsc.moe_a8_in_desc[0].meta != nullptr,
              "FITQ2 engine loads shared moe_a8_in_desc");
        check(dsc.i8_gemm == nullptr && dsc.head.mat.fmt && dsc.head.mat.fmt->has_a8(),
              "FITQ2 engine uses A8 head and skips legacy dense INT8 cache");
        ds41_set_prefill_window(*eng_chunk, 0);
        eng_chunk->set_ignore_eos(true);
        tok_short = eng_chunk->generate_spec(short_p, 8, -1, nullptr);
        eng_chunk->spec_abort(0);
        eng_chunk->spec_begin(long_p, 8, -1);
        check(eng_chunk->first_logits(lg_chunk), "FITQ2 chunked first_logits ready");
        while (eng_chunk->spec_advance()) {}
        tok_long_chunk = eng_chunk->spec_finish(nullptr);

        auto eng_lm = make_ds41_engine(g, cfg, ctx, full, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        ds41_set_prefill_window(*eng_lm, 128);
        eng_lm->set_ignore_eos(true);
        eng_lm->spec_begin(long_p, 8, -1);
        check(eng_lm->first_logits(lg_lm), "FITQ2 layer-major first_logits ready");
        while (eng_lm->spec_advance()) {}
        tok_long_lm = eng_lm->spec_finish(nullptr);

        float diff_cl = 0.f;
        for (size_t i = 0; i < size_t(V); ++i) {
            check(std::isfinite(lg_chunk[i]) && std::isfinite(lg_lm[i]), "FITQ2 prefill logits finite");
            diff_cl = std::max(diff_cl, std::fabs(lg_chunk[i] - lg_lm[i]));
        }
        std::fprintf(stderr, "ds41 FITQ2 prefill parity: chunk-vs-lm=%.4g\n", diff_cl);
        check(diff_cl < 0.05f && tok_long_chunk == tok_long_lm,
              "FITQ2 chunked vs layer-major prefill parity (max_abs=" + std::to_string(diff_cl) + ")");
    }

    // 1b) Fused gate_up read_pair_slice_part matches separate read_slice_body bitwise across n_parts & drop_pages.
    {
        const auto &tg = g.tensors.at("blk.0.ffn_gate_exps.weight");
        const auto &tu = g.tensors.at("blk.0.ffn_up_exps.weight");
        check(bool(tg.read_pair_slice_part), "FITQ2 fused gate_up exposes read_pair_slice_part");
        const size_t pad_b = size_t(tg.slot_bytes);
        for (int e = 0; e < cfg.n_experts; ++e) {
            std::vector<char> ref_g(pad_b, char(0x55)), ref_u(pad_b, char(0x55));
            tg.read_slice_body(uint64_t(e), ref_g.data(), pad_b, false);
            tu.read_slice_body(uint64_t(e), ref_u.data(), pad_b, false);
            FitqMat hg{};
            std::memcpy(&hg, ref_g.data(), sizeof(hg));
            const size_t own_b = size_t(hg.slot_bytes);
            for (bool drop : {false, true}) {
                for (int np : {1, 2, 4, 8}) {
                    std::vector<char> got_g(pad_b, char(0xAA)), got_u(pad_b, char(0xAA));
                    for (int pi = 0; pi < np; ++pi)
                        tg.read_pair_slice_part(uint64_t(e), pi, np, got_g.data(), pad_b, got_u.data(), pad_b, drop);
                    bool pad_tail_clean = true;
                    for (size_t bi = own_b; bi < pad_b; ++bi)
                        if (got_g[bi] != char(0xAA) || got_u[bi] != char(0xAA)) pad_tail_clean = false;
                    check(std::memcmp(got_g.data(), ref_g.data(), own_b) == 0 &&
                              std::memcmp(got_u.data(), ref_u.data(), own_b) == 0 && pad_tail_clean,
                          "FITQ2 read_pair_slice_part padded exact (e=" + std::to_string(e) + " np=" +
                              std::to_string(np) + " drop=" + std::to_string(int(drop)) + ")");
                    std::vector<char> cg(own_b, char(0xCC)), cu(own_b, char(0xCC));
                    for (int pi = 0; pi < np; ++pi)
                        tg.read_pair_slice_part(uint64_t(e), pi, np, cg.data(), own_b, cu.data(), own_b, drop);
                    check(std::memcmp(cg.data(), ref_g.data(), own_b) == 0 &&
                              std::memcmp(cu.data(), ref_u.data(), own_b) == 0,
                          "FITQ2 read_pair_slice_part compact exact (e=" + std::to_string(e) + " np=" +
                              std::to_string(np) + " drop=" + std::to_string(int(drop)) + ")");
                }
            }
        }
    }

    // 2) Bounded partial expert bank (4/8 slots/layer -> evictions) matches full-bank layer-major.
    {
        const auto &gt = g.tensors.at("blk.0.ffn_gate_exps.weight");
        const size_t per_exp_layer = 3u * size_t(gt.bytes / gt.ne[2]);
        const size_t cap4_budget = size_t(cfg.n_layer) * 4u * per_exp_layer;
        auto bounded = make_ds41_engine(g, cfg, ctx, full, {}, cap4_budget, /*reference_quant=*/true, 0, nullptr, false);
        ds41_set_prefill_window(*bounded, 128);
        bounded->set_ignore_eos(true);
        bounded->spec_begin(long_p, 8, -1);
        std::vector<float> lg_b;
        check(bounded->first_logits(lg_b), "FITQ2 bounded first_logits ready");
        while (bounded->spec_advance()) {}
        const auto tok_b = bounded->spec_finish(nullptr);
        int total_cap = 0;
        for (int l = 0; l < cfg.n_layer; ++l) {
            const int cap_l = ds41_bank_capacity(*bounded, l);
            check(cap_l >= 4 && cap_l < 8, "FITQ2 bounded engine allocates partial bank slots (< 8)");
            total_cap += cap_l;
        }
        check(total_cap > 4 * cfg.n_layer,
              "FITQ2 mixed-code SizedSlots fits strictly more total slots than uniform 4*L widest budget");
        float diff_b = 0.f;
        for (size_t i = 0; i < size_t(V); ++i) diff_b = std::max(diff_b, std::fabs(lg_b[i] - lg_lm[i]));
        check(diff_b < 1e-4f && tok_b == tok_long_lm,
              "FITQ2 bounded-bank (evictions) matches full-bank layer-major (max_abs=" + std::to_string(diff_b) + ")");
    }

    // 3) Speculative verify (n=4) matches sequential step().
    g_fitq2_failures += ds41_check_verify_parity(g, cfg, ctx, short_p, 0, "FITQ2 verify n=4");

    // 4) Embedded BF16 DSpark MTP on FITQ2 target: both GPU BF16 experts and CPU BF16->Q8_0 (128) / Q4_K (256) match.
    for (bool cpu_exp : {false, true}) {
        auto eng_ds = make_ds41_engine(g, cfg, ctx, full, {}, 0, /*reference_quant=*/true, 0, nullptr, false,
                                       0, fdir, /*dspark_cpu_experts=*/cpu_exp);
        eng_ds->set_ignore_eos(true);
        uint64_t st[5] = {};
        const auto tok_ds = eng_ds->generate_spec(short_p, 8, 4, st);
        check(tok_ds == tok_short,
              std::string("FITQ2 + embedded BF16 DSpark (") + (cpu_exp ? "CPU Q8_0" : "GPU BF16") +
                  ") matches greedy baseline token-for-token");
    }
    {
        const std::string q4dir = write_synth_fitq2_target_folder(parent_dir, /*graph_eligible=*/false,
                                                                  /*experts_override=*/4, "synth-ds41-fitq2-q4k",
                                                                  /*with_dspark=*/true, /*hf_dim=*/256);
        const GgufFile gq4 = gguf_open(q4dir);
        const Ds41Config cq4 = ds41_parse_config(gq4);
        const LayerRange fq4{0, uint32_t(cq4.n_layer)};
        auto eng_base = make_ds41_engine(gq4, cq4, ctx, fq4, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        eng_base->set_ignore_eos(true);
        const auto tok_base = eng_base->generate_spec(short_p, 8, -1, nullptr);
        auto eng_q4 = make_ds41_engine(gq4, cq4, ctx, fq4, {}, 0, /*reference_quant=*/true, 0, nullptr, false,
                                       0, q4dir, /*dspark_cpu_experts=*/true);
        eng_q4->set_ignore_eos(true);
        const auto &ds_q4 = static_cast<const Ds41Cuda &>(*eng_q4);
        const size_t expect_q4_b = size_t(2) * size_t(4) * size_t(3) * size_t(256) * size_t(144);
        check(ds_q4.dspark && ds_q4.dspark->cpu_experts_enabled() &&
                  ds_q4.dspark->cpu_experts_bytes() == expect_q4_b,
              "FITQ2 + embedded BF16 DSpark (H=256, F=256) quantizes CPU experts to GGML_Q4_K");
        const size_t head_ws_need = ds_q4.head.mat.fmt
            ? ds_q4.head.mat.fmt->a8_workspace_bytes(ds_q4.head.mat, ds_q4.dspark->max_draft_slots(), false)
            : 0u;
        const size_t dspark_ws_before = ds_q4.dspark->a8_workspace_bytes();
        check(dspark_ws_before >= head_ws_need && head_ws_need > 0u,
              "DSpark pre-sizes FITQ A8 workspace for target lm_head at init (no cold draft() realloc)");
        uint64_t st4[5] = {};
        const auto tok_q4 = eng_q4->generate_spec(short_p, 8, 4, st4);
        check(tok_q4 == tok_base, "FITQ2 + embedded BF16 DSpark (CPU Q4_K) matches greedy baseline token-for-token");
        check(ds_q4.dspark->a8_workspace_bytes() == dspark_ws_before,
              "DSpark FITQ A8 workspace stays unchanged across draft() calls");
        std::filesystem::remove_all(q4dir);
    }

    // 5) 2-GPU layer split parity on FITQ2 target (when >= 2 SM80+ GPUs exist).
    int devices = 0;
    if (cudaGetDeviceCount(&devices) == cudaSuccess && devices >= 2 && device_caps(1).mma_m16n8) {
        EngineOptions sopt;
        sopt.split_layers = true;
        sopt.fit = false;
        sopt.prompt_cache = true;
        sopt.prompt_cache_set = true;
        sopt.split_at = {2};
        Model split_m(fdir, "", ctx, 1, sopt);
        split_m.set_ignore_eos(true);
        const auto s_long = split_m.generate_spec(long_p, 8, -1, nullptr);
        check(s_long == tok_long_lm, "2-GPU auto-split FITQ2 target matches 1-GPU token-for-token");
    }
    std::filesystem::remove_all(fdir);

    // 6) Graph-eligible FITQ2 target (head_dim=512, nh=16, idx=32x128, mixed fq2p5/fq3p5):
    //    6a) Full-bank graphed decode (parity flip + bank release/recapture) matches eager bitwise.
    //    6b) Partial-VRAM HostTier RAM -> GPU transient scratch A8 dedup (scr_a8) n=5 verify matches full-bank bitwise.
    //    6c) Partial-VRAM HostTier CPU lane (cpu_fitq2 mixed padded slots) graphed decode + verify(3) matches eager bitwise
    //        and hybrid verify(5) matches full-bank.
    {
        const std::string gdir = write_synth_fitq2_target_folder(parent_dir, /*graph_eligible=*/true,
                                                                 /*experts_override=*/8, "synth-ds41-fitq2-graph",
                                                                 /*with_dspark=*/false);
        const GgufFile gg = gguf_open(gdir);
        const Ds41Config gcfg = ds41_parse_config(gg);
        ds41_validate_schema(gg, gcfg);
        const uint32_t gctx = 512, gV = uint32_t(gcfg.vocab);
        const LayerRange gfull{0, uint32_t(gcfg.n_layer)};
        std::vector<uint32_t> gp(140);
        for (size_t i = 0; i < gp.size(); ++i) gp[i] = uint32_t((i * 7 + (i / 11) * 5 + 3) % gV);

        // 6a) Full-bank graphed vs eager decode.
        auto run_g = [&](bool disable_graphs, bool drop_bank_mid, std::vector<float> &out_logits) {
            auto eng = make_ds41_engine(gg, gcfg, gctx, gfull, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
            eng->set_ignore_eos(true);
            auto &ds = static_cast<Ds41Cuda &>(*eng);
            if (disable_graphs) ds.set_decode_graphs_disabled(true);
            ds.spec_begin(gp, 1, 0);
            uint32_t cur = ds.spec_tokens(0).at(0);
            std::vector<uint32_t> toks = {cur};
            for (int s = 0; s < 6; ++s) {
                if (drop_bank_mid && s == 3 && ds.bank) {
                    ds.synchronize();
                    ds.bank->release_bank(0);
                }
                cur = ds.step(cur, uint32_t(gp.size()) + uint32_t(s), true, nullptr);
                toks.push_back(cur);
            }
            if (!disable_graphs) {
                const auto &dg0 = ds.decode_graphs.at(0);
                check(dg0.pre[0] && dg0.pre[1] && dg0.moe_hit,
                      "FITQ2 graph-eligible decode captured merged pre[0], pre[1], and moe_hit graphs");
                // Verify exact byte-capacity checks in can_graph_decode_layer / can_graph_verify_layer
                // and capture-time fail-loud guard in a8_ws_or_null.
                const int test_pos = int(gp.size());
                check(ds.can_graph_decode_layer(ds.local[0], 0, test_pos) &&
                          ds.can_graph_verify_layer(ds.local[0], 0, test_pos, 3),
                      "FITQ2 graph eligibility true with pre-sized A8 expert workspaces");
                const size_t saved_act = ds.a8_exp_act_ws_bytes, saved_ex = ds.a8_exp_extra_ws_bytes;
                ds.a8_exp_act_ws_bytes = 1u;
                check(!ds.can_graph_decode_layer(ds.local[0], 0, test_pos) &&
                          !ds.can_graph_verify_layer(ds.local[0], 0, test_pos, 3),
                      "FITQ2 graph eligibility rejects undersized a8_exp_act_ws_bytes");
                ds.a8_exp_act_ws_bytes = saved_act;
                ds.a8_exp_extra_ws_bytes = 1u;
                check(!ds.can_graph_decode_layer(ds.local[0], 0, test_pos) &&
                          !ds.can_graph_verify_layer(ds.local[0], 0, test_pos, 3),
                      "FITQ2 graph eligibility rejects undersized a8_exp_extra_ws_bytes");
                ds.a8_exp_extra_ws_bytes = saved_ex;
                // Under active stream capture, undersized workspace throws loudly rather than returning nullptr.
                cudaStream_t cap_s = nullptr;
                ds41_check(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking), "creating capture test stream");
                ds41_check(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal), "starting capture test");
                bool threw_cap = false;
                try {
                    (void) Ds41Cuda::a8_ws_or_null(ds.a8_dense_ws, 16u, 32u, cap_s);
                } catch (const std::runtime_error &) {
                    threw_cap = true;
                }
                cudaGraph_t tmp_g = nullptr;
                (void) cudaStreamEndCapture(cap_s, &tmp_g);
                if (tmp_g) (void) cudaGraphDestroy(tmp_g);
                (void) cudaStreamDestroy(cap_s);
                check(threw_cap, "a8_ws_or_null throws loudly on undersized workspace during CUDA graph capture");
            }
            out_logits.resize(size_t(gV));
            ds41_check(cudaMemcpy(out_logits.data(), eng->logits(), size_t(gV) * sizeof(float), cudaMemcpyDeviceToHost),
                       "reading FITQ2 decode graph logits");
            return toks;
        };
        std::vector<float> lg_eager, lg_graph;
        const auto tg_eager = run_g(true, false, lg_eager);
        const auto tg_graph = run_g(false, true, lg_graph);
        check(tg_graph == tg_eager && std::memcmp(lg_graph.data(), lg_eager.data(), size_t(gV) * sizeof(float)) == 0,
              "FITQ2 graphed decode matches eager bitwise across parity flip and bank rebuild");

        // 6b) Partial-VRAM (2/8 slots) + HostTier RAM -> GPU transient scratch A8 dedup (scr_a8) vs full-bank verify(5).
        const auto &gt = gg.tensors.at("blk.0.ffn_gate_exps.weight");
        const size_t cap2_budget = size_t(gcfg.n_layer) * 2u * 3u * size_t(gt.bytes / gt.ne[2]);
        std::vector<int> all_e(size_t(gcfg.n_experts));
        std::iota(all_e.begin(), all_e.end(), 0);
        const std::vector<uint32_t> p_v(gp.begin(), gp.begin() + 32);
        const std::vector<uint32_t> v_blk(gp.begin() + 32, gp.begin() + 37);
        const int vn = int(v_blk.size());
        std::vector<uint32_t> ref_vnext(size_t(vn), 0u);
        std::vector<float> ref_vlg(size_t(vn) * size_t(gV), 0.f);
        {
            auto ref_v = make_ds41_engine(gg, gcfg, gctx, gfull, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
            ref_v->set_ignore_eos(true);
            check(ref_v->prefill_state(p_v, 0), "FITQ2 verify dedup: full-bank prefill_state");
            ref_v->verify(v_blk.data(), vn, 32u, ref_vnext.data());
            ds41_check(cudaMemcpy(ref_vlg.data(), ref_v->verify_logits(), ref_vlg.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copying FITQ2 full-bank verify logits");
            ref_v->commit(0);
        }
        for (bool compact_tier : {false, true}) {
            auto eng = make_ds41_engine(gg, gcfg, gctx, gfull, {}, cap2_budget, /*reference_quant=*/true, 0, nullptr, false);
            eng->set_ignore_eos(true);
            auto &ds = static_cast<Ds41Cuda &>(*eng);
            attach_fitq2_host_tier_cpu(ds, gg, gcfg, size_t(gcfg.n_experts), compact_tier);
            if (compact_tier) {
                check(ds.host_tier->has_expert_classes(), "FITQ2 compact tier activates per-expert size classes");
                const auto cal = ds.cpu_exec->calibrate(ds.layer_cpu_desc[0]);
                check(cal.valid(), "FITQ2 compact_sized HostTierCpuExec::calibrate succeeds");
            }
            const size_t scr_b = ds.bank->init_transient_scratch(8, ds.max_layer_slot_bytes);
            check(scr_b > 0 && ds.bank->transient_scratch_slots() == 8,
                  "FITQ2 verify scr_a8: initialized 8-slot transient scratch");
            for (int l = 0; l < gcfg.n_layer; ++l) {
                HostExpertTier::CpuLaneFetch f;
                ds.bank->begin_cpu_lane_fetch(l, all_e, f, false);
                ds.bank->finish_cpu_lane_fetch(f);
                ds.bank->release_host_tier_pins();
            }
            HostTierCpuExec::StageProf cpu_prof{};
            ds.cpu_exec->set_stage_prof(&cpu_prof);
            ds.layer_cpu_cost.assign(size_t(gcfg.n_layer), HostTierCpuTiming{100.0, 10.0, 4});
            check(eng->prefill_state(p_v, 0), "FITQ2 verify scr_a8: partial-VRAM prefill_state");
            std::vector<uint32_t> got_vnext(size_t(vn), 0u);
            const uint64_t hits_before = ds.host_tier->index_stats().hits;
            eng->verify(v_blk.data(), vn, 32u, got_vnext.data());
            std::vector<float> got_vlg(size_t(vn) * size_t(gV), 0.f);
            ds41_check(cudaMemcpy(got_vlg.data(), eng->verify_logits(), got_vlg.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copying FITQ2 scr_a8 verify logits");
            eng->commit(0);
            check(ds.host_tier->index_stats().hits > hits_before && cpu_prof.s1_up_ms == 0.0,
                  "FITQ2 verify scr_a8: hit HostExpertTier RAM and ran GPU scr_a8 with 0 CPU calls");
            check(got_vnext == ref_vnext &&
                      std::memcmp(got_vlg.data(), ref_vlg.data(), got_vlg.size() * sizeof(float)) == 0,
                  std::string("FITQ2 verify scr_a8 (compact=") + (compact_tier ? "1" : "0") +
                      "): GPU transient scratch A8 dedup n=5 matches full-bank bitwise");

            // Hybrid CPU-lane (cpu_fitq2 mixed fq2p5/fq3p5 slots) + GPU scr_a8 verify(5) parity.
            cpu_prof = {};
            ds.layer_cpu_cost.assign(size_t(gcfg.n_layer), HostTierCpuTiming{0.0001, 0.00001, 4});
            std::vector<uint32_t> got_mix_next(size_t(vn), 0u);
            eng->verify(v_blk.data(), vn, 32u, got_mix_next.data());
            std::vector<float> got_mix_lg(size_t(vn) * size_t(gV), 0.f);
            ds41_check(cudaMemcpy(got_mix_lg.data(), eng->verify_logits(), got_mix_lg.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copying FITQ2 hybrid verify logits");
            eng->commit(0);
            ds.cpu_exec->set_stage_prof(nullptr);
            float mix_diff = 0.f, max_ref = 0.f;
            for (size_t i = 0; i < got_mix_lg.size(); ++i) {
                max_ref = std::max(max_ref, std::fabs(ref_vlg[i]));
                mix_diff = std::max(mix_diff, std::fabs(got_mix_lg[i] - ref_vlg[i]));
            }
            std::fprintf(stderr, "ds41 FITQ2 verify hybrid CPU-lane (compact=%d): max_ref=%.4g max_abs=%.4g\n",
                         int(compact_tier), max_ref, mix_diff);
            check(cpu_prof.s1_up_ms > 0.0 && got_mix_next == ref_vnext && mix_diff < std::max(0.05f, 0.02f * max_ref),
                  std::string("FITQ2 verify hybrid CPU-lane (compact=") + (compact_tier ? "1" : "0") +
                      ") n=5 parity (max_abs=" + std::to_string(mix_diff) + ", max_ref=" + std::to_string(max_ref) + ")");
        }

        // 6c) Graphed vs eager decode + verify(3) under FITQ2 HostTier CPU lane.
        auto run_cpu_g = [&](bool disable_graphs, std::vector<float> &out_logits, std::vector<float> &out_vlogits) {
            HostTierCpuExec::StageProf cpu_prof{};
            auto eng = make_ds41_engine(gg, gcfg, gctx, gfull, {}, cap2_budget, /*reference_quant=*/true, 0, nullptr, false);
            eng->set_ignore_eos(true);
            auto &ds = static_cast<Ds41Cuda &>(*eng);
            attach_fitq2_host_tier_cpu(ds, gg, gcfg, size_t(gcfg.n_experts));
            const size_t scr_b = ds.bank->init_transient_scratch(8, ds.max_layer_slot_bytes);
            check(scr_b > 0 && ds.bank->transient_scratch_slots() == 8,
                  "FITQ2 verify scr_a8: initialized 8-slot transient scratch");
            for (int l = 0; l < gcfg.n_layer; ++l) {
                HostExpertTier::CpuLaneFetch f;
                ds.bank->begin_cpu_lane_fetch(l, all_e, f, false);
                ds.bank->finish_cpu_lane_fetch(f);
                ds.bank->release_host_tier_pins();
            }
            ds.cpu_exec->set_stage_prof(&cpu_prof);
            if (disable_graphs) ds.set_decode_graphs_disabled(true);
            ds.spec_begin(gp, 1, 0);
            uint32_t cur = ds.spec_tokens(0).at(0), pos = uint32_t(gp.size());
            std::vector<uint32_t> toks = {cur};
            cpu_prof = {};
            for (int s = 0; s < 4; ++s) {
                cur = ds.step(uint32_t((cur + uint32_t(s * 5)) % gV), pos++, true, nullptr);
                (void)ds.bank->quiesce_drip_noexcept();
                toks.push_back(cur);
            }
            check(cpu_prof.s1_up_ms > 0.0, "FITQ2 graphed CPU-lane decode executed cpu_fitq2");
            cpu_prof = {};
            for (int vi = 0; vi < 4; ++vi) {
                uint32_t vb[3] = {cur, uint32_t((cur + 3u + uint32_t(vi * 5)) % gV),
                                  uint32_t((cur + 7u + uint32_t(vi * 7)) % gV)}, vn3[3] = {};
                ds.forward_verify(vb, int(pos), 3, vn3, false);
                if (vi == 3) {
                    out_vlogits.resize(3u * size_t(gV));
                    ds41_check(cudaMemcpy(out_vlogits.data(), eng->verify_logits(), out_vlogits.size() * sizeof(float),
                                          cudaMemcpyDeviceToHost), "reading FITQ2 graph CPU-lane verify logits");
                }
                ds.commit_verify(1);
                (void)ds.bank->quiesce_drip_noexcept();
                cur = vn3[0]; ++pos; toks.insert(toks.end(), vn3, vn3 + 3);
            }
            check(cpu_prof.s1_up_ms > 0.0, "FITQ2 graphed CPU-lane verify(3) executed cpu_fitq2");
            out_logits.resize(size_t(gV));
            ds41_check(cudaMemcpy(out_logits.data(), eng->logits(), size_t(gV) * sizeof(float), cudaMemcpyDeviceToHost),
                       "reading FITQ2 graph CPU-lane logits");
            ds.cpu_exec->set_stage_prof(nullptr);
            return toks;
        };
        std::vector<float> lc_eager, lc_graph, vlc_eager, vlc_graph;
        const auto tc_eager = run_cpu_g(true, lc_eager, vlc_eager);
        const auto tc_graph = run_cpu_g(false, lc_graph, vlc_graph);
        check(tc_graph == tc_eager &&
                  std::memcmp(lc_graph.data(), lc_eager.data(), size_t(gV) * sizeof(float)) == 0 &&
                  std::memcmp(vlc_graph.data(), vlc_eager.data(), vlc_eager.size() * sizeof(float)) == 0,
              "FITQ2 graphed decode + verify(3) with HostTier CPU lane matches eager bitwise");
        std::filesystem::remove_all(gdir);
    }

    std::puts("ds41 test: FITQ 2.0 target end-to-end (A8 dense/MoE/verify/graphs/scr_a8/CPU/DSpark) OK");
}

}  // namespace

int ds41_cuda_fitq2_tests(const std::string &iq_path) {
    g_fitq2_failures = 0;
    test_fitq2_target_end_to_end(std::filesystem::path(iq_path).parent_path().string());
    return g_fitq2_failures;
}
