#pragma once
// Synthetic DeepSeek-V4.1 FITQ 2.0 (+ Engram + optional BF16 DSpark MTP) folder builder
// shared by tests/ds41_cuda_fitq2.cpp and tests/ds41_hip.cpp.
#include "fitq_mat.hpp"
#include "hf_test_util.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace tqllm_test {

inline std::string write_synth_fitq2_target_folder(const std::string & parent_dir, bool graph_eligible = false,
                                                   uint64_t experts_override = 0, const char * sub_tag = nullptr,
                                                   bool with_dspark = true, uint64_t hf_dim = 128) {
    namespace fs = std::filesystem;
    using ST = SafetensorEntry;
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
    auto push_man = [&](const std::string & key, const std::string & body) {
        if (!man_tensors.empty()) man_tensors += ",";
        man_tensors += "\"" + key + "\":" + body;
    };
    auto make_u32_rand = [](const std::vector<uint64_t> & shape, uint32_t seed) -> ST {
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
    auto make_u8_rand = [](const std::vector<uint64_t> & shape, uint32_t seed) -> ST {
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
            const uint16_t h = f32_to_f16_bits(lo_v + span_v * float(s & 0xffffu) / 65535.0f);
            std::memcpy(b.data() + i * 2u, &h, 2u);
        }
        return {"F16", {rows}, std::move(b)};
    };

    auto add_sign = [&](const std::string & sname, uint64_t n, uint32_t seed) {
        const std::string bk = sname + ".bits";
        ts[bk] = make_u32_rand({n / 32u}, seed);
        push_man(sname, "{\"kind\":\"signs\",\"block\":128,\"n\":" + std::to_string(n) +
                            ",\"parts\":{\"bits\":\"" + bk + "\"}}");
    };
    auto add_packed = [&](const std::string & mname, const char * code_str, uint8_t code_id,
                          uint64_t rows, uint64_t cols, uint64_t rot_out, const std::string & sign_in,
                          float unit, uint32_t seed, float s_lo = 0.008f, float s_span = 0.012f) {
        const uint32_t tb = tqllm::fitq_tile_bytes(code_id);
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
    auto add_plain8 = [&](const std::string & mname, uint64_t rows, uint64_t cols,
                          uint64_t rot_in, uint64_t rot_out, const std::string & sign_in,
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
        ts["norm.weight"] = {"BF16", {H}, bf16_rand_bytes(H, 103, 0.05f, 1.0f)};
        add_sign("G.in.head", H, 104);
        add_plain8("head.weight", V, H, 128, 1, "G.in.head", 105, 0.001f, 0.002f);
    }

    for (uint64_t l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const std::string lp = "L" + std::to_string(l) + ".";
        const uint32_t s0 = uint32_t(300 + l * 200);
        ts[p + "attn_norm.weight"] = {"BF16", {H}, bf16_rand_bytes(H, s0 + 1, 0.05f, 1.0f)};
        ts[p + "ffn_norm.weight"] = {"BF16", {H}, bf16_rand_bytes(H, s0 + 2, 0.05f, 1.0f)};
        add_sign(lp + "in.h", H, s0 + 3);
        add_sign(lp + "in.qr", qr, s0 + 4);
        add_sign(lp + "in.woa", (nh * D) / og, s0 + 5);
        add_sign(lp + "in.wob", og * orank, s0 + 6);
        add_sign(lp + "in.f", F, s0 + 7);
        add_sign(lp + "in.exps", H, s0 + 8);

        add_packed(p + "attn.wq_a.weight", "fq4", tqllm::kFitqCodeFq4, qr, H, 128, lp + "in.h", 0.12f, s0 + 10);
        ts[p + "attn.q_norm.weight"] = {"BF16", {qr}, bf16_rand_bytes(qr, s0 + 11, 0.05f, 1.0f)};
        add_packed(p + "attn.wq_b.weight", "fq6", tqllm::kFitqCodeFq6, nh * D, qr, 128, lp + "in.qr", 0.035f, s0 + 12);
        if (D >= 256)
            add_packed(p + "attn.wkv.weight", "fq6", tqllm::kFitqCodeFq6, D, H, 128, lp + "in.h", 0.035f, s0 + 13);
        else
            add_plain8(p + "attn.wkv.weight", D, H, 128, 1, lp + "in.h", s0 + 13);
        ts[p + "attn.kv_norm.weight"] = {"BF16", {D}, bf16_rand_bytes(D, s0 + 14, 0.05f, 1.0f)};
        ts[p + "attn.attn_sink"] = {"F32", {nh}, f32_rand_bytes(nh, s0 + 15, 0.1f)};
        // Unsliced grouped attn.wo_a.weight exercises fitq::slice_fitq2_dense_rows in ds41_load_matrix.
        add_packed(p + "attn.wo_a.weight", "fq6", tqllm::kFitqCodeFq6, og * orank, (nh * D) / og, 128, lp + "in.woa", 0.035f, s0 + 16);
        add_packed(p + "attn.wo_b.weight", "fq6", tqllm::kFitqCodeFq6, H, og * orank, 128, lp + "in.wob", 0.035f, s0 + 17);

        for (const char * k : {"attn", "ffn"}) {
            const uint64_t mix = (2 + hc) * hc;
            const uint32_t ks = s0 + (std::strcmp(k, "attn") == 0 ? 20u : 25u);
            ts[p + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, f32_rand_bytes(mix * hc * H, ks, 0.02f)};
            ts[p + "hc_" + k + "_base"] = {"F32", {mix}, f32_rand_bytes(mix, ks + 1, 0.05f)};
            ts[p + "hc_" + k + "_scale"] = {"F32", {3}, f32_rand_bytes(3, ks + 2, 0.02f, 0.1f)};
        }

        if (l == 0 || l == 2) {
            if (D >= 256) {
                add_sign(lp + "in.d", D, s0 + 30);
                add_packed(p + "attn.compressor.wkv.weight", "fq6", tqllm::kFitqCodeFq6, D, H, 128, lp + "in.h", 0.035f, s0 + 31);
                add_packed(p + "attn.compressor.wgate.weight", "fq6", tqllm::kFitqCodeFq6, D, H, 128, lp + "in.h", 0.035f, s0 + 32);
                add_packed(p + "attn.indexer.wk.weight", "fq2p5", tqllm::kFitqCodeFq2p5, idim, D, 128, lp + "in.d", 0.13025466f, s0 + 33);
            } else {
                add_plain8(p + "attn.compressor.wkv.weight", D, H, 128, 1, lp + "in.h", s0 + 31);
                add_plain8(p + "attn.compressor.wgate.weight", D, H, 128, 1, lp + "in.h", s0 + 32);
                ts[p + "attn.indexer.wk.weight"] = {"F16", {idim, D}, f16_rand_bytes(idim * D, s0 + 33, 0.1f)};
            }
            ts[p + "attn.compressor.norm.weight"] = {"BF16", {D}, bf16_rand_bytes(D, s0 + 34, 0.05f, 1.0f)};
            ts[p + "attn.indexer.k_norm.weight"] = {"BF16", {idim}, bf16_rand_bytes(idim, s0 + 35, 0.05f, 1.0f)};
            add_packed(p + "attn.indexer.wq_b.weight", "fq4", tqllm::kFitqCodeFq4, ih * idim, qr, 128, lp + "in.qr", 0.12f, s0 + 36);
            ts[p + "attn.indexer.weights_proj.weight"] = {"F16", {ih, H}, f16_rand_bytes(ih * H, s0 + 37, 0.1f)};
        }

        if (l == 1) {
            const uint64_t erows = 17 + 19 + 23 + 29;
            const uint32_t rw = tqllm::fitq2_row_words(tqllm::kFitqCodeFq6, uint32_t(edim));
            ts[p + "engram.embed.weight.streams"] = make_u32_rand({erows, uint64_t(rw)}, s0 + 40);
            ts[p + "engram.embed.weight.scale"] = make_f16_pos(erows, s0 + 41, 0.003f, 0.004f);
            push_man(p + "engram.embed.weight",
                     "{\"kind\":\"packedrow\",\"code\":\"fq6\",\"shape\":[" + std::to_string(erows) + "," +
                         std::to_string(edim) + "],\"unit\":0.035497755,\"parts\":{\"streams\":\"" + p +
                         "engram.embed.weight.streams\",\"scale\":\"" + p + "engram.embed.weight.scale\"}}");
            add_sign(lp + "in.engram", 4 * edim, s0 + 42);
            add_packed(p + "engram.wkv.weight", "fq4", tqllm::kFitqCodeFq4, H * (hc + 1), 4 * edim, 128, lp + "in.engram", 0.12f, s0 + 43);
            ts[p + "engram.k_weight"] = {"F32", {hc, H}, f32_rand_bytes(hc * H, s0 + 44, 0.2f)};
            ts[p + "engram.q_weight"] = {"F32", {hc, H}, f32_rand_bytes(hc * H, s0 + 45, 0.2f)};
        }

        ts[p + "ffn.gate.weight"] = {"F16", {E, H}, f16_rand_bytes(E * H, s0 + 50, 0.15f)};
        ts[p + "ffn.gate.bias"] = {"F32", {E}, f32_rand_bytes(E, s0 + 51, 0.05f)};
        add_packed(p + "ffn.shared_experts.w1.weight", "fq4", tqllm::kFitqCodeFq4, F, H, 128, lp + "in.h", 0.12f, s0 + 52);
        add_packed(p + "ffn.shared_experts.w3.weight", "fq4", tqllm::kFitqCodeFq4, F, H, 128, lp + "in.h", 0.12f, s0 + 53);
        add_packed(p + "ffn.shared_experts.w2.weight", "fq4", tqllm::kFitqCodeFq4, H, F, 128, lp + "in.f", 0.12f, s0 + 54);

        // Fused gate_up + down routed experts with mixed fq2p5 / fq3p5 codes and shared gate_up sign_in.
        for (uint64_t e = 0; e < E; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            const bool is_2p5 = (e % 2u) == 0u;
            const char * cstr = is_2p5 ? "fq2p5" : "fq3p5";
            const uint8_t cid = is_2p5 ? tqllm::kFitqCodeFq2p5 : tqllm::kFitqCodeFq3p5;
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
        ts["mtp.0.main_proj.weight"] = {"BF16", {H, 2 * H}, bf16_rand_bytes(H * 2 * H, ds0 + 1, 0.08f)};
        ts["mtp.0.main_norm.weight"] = {"BF16", {H}, bf16_rand_bytes(H, ds0 + 2, 0.05f, 1.0f)};
        for (uint64_t ml = 0; ml < ds_L; ++ml) {
            const std::string mp = "mtp." + std::to_string(ml) + ".";
            const uint32_t ms = ds0 + 100 + uint32_t(ml * 200);
            ts[mp + "attn_norm.weight"] = {"BF16", {H}, bf16_rand_bytes(H, ms + 1, 0.05f, 1.0f)};
            ts[mp + "ffn_norm.weight"] = {"BF16", {H}, bf16_rand_bytes(H, ms + 2, 0.05f, 1.0f)};
            ts[mp + "attn.wq_a.weight"] = {"BF16", {qr, H}, bf16_rand_bytes(qr * H, ms + 3, 0.08f)};
            ts[mp + "attn.q_norm.weight"] = {"BF16", {qr}, bf16_rand_bytes(qr, ms + 4, 0.05f, 1.0f)};
            ts[mp + "attn.wq_b.weight"] = {"BF16", {nh * D, qr}, bf16_rand_bytes(nh * D * qr, ms + 5, 0.08f)};
            ts[mp + "attn.wkv.weight"] = {"BF16", {D, H}, bf16_rand_bytes(D * H, ms + 6, 0.08f)};
            ts[mp + "attn.kv_norm.weight"] = {"BF16", {D}, bf16_rand_bytes(D, ms + 7, 0.05f, 1.0f)};
            ts[mp + "attn.attn_sink"] = {"F32", {nh}, f32_rand_bytes(nh, ms + 8, 0.1f)};
            ts[mp + "attn.wo_a.weight"] = {"BF16", {og * orank, (nh * D) / og},
                                           bf16_rand_bytes(og * orank * (nh * D) / og, ms + 9, 0.08f)};
            ts[mp + "attn.wo_b.weight"] = {"BF16", {H, og * orank}, bf16_rand_bytes(H * og * orank, ms + 10, 0.08f)};
            for (const char * k : {"attn", "ffn"}) {
                const uint64_t mix = (2 + hc) * hc;
                const uint32_t ks = ms + (std::strcmp(k, "attn") == 0 ? 20u : 25u);
                ts[mp + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, f32_rand_bytes(mix * hc * H, ks, 0.02f)};
                ts[mp + "hc_" + k + "_base"] = {"F32", {mix}, f32_rand_bytes(mix, ks + 1, 0.05f)};
                ts[mp + "hc_" + k + "_scale"] = {"F32", {3}, f32_rand_bytes(3, ks + 2, 0.02f, 0.1f)};
            }
            ts[mp + "ffn.gate.weight"] = {"BF16", {ds_E, H}, bf16_rand_bytes(ds_E * H, ms + 30, 0.12f)};
            ts[mp + "ffn.gate.bias"] = {"F32", {ds_E}, f32_rand_bytes(ds_E, ms + 31, 0.05f)};
            ts[mp + "ffn.shared_experts.w1.weight"] = {"BF16", {F, H}, bf16_rand_bytes(F * H, ms + 32, 0.08f)};
            ts[mp + "ffn.shared_experts.w3.weight"] = {"BF16", {F, H}, bf16_rand_bytes(F * H, ms + 33, 0.08f)};
            ts[mp + "ffn.shared_experts.w2.weight"] = {"BF16", {H, F}, bf16_rand_bytes(H * F, ms + 34, 0.08f)};
            for (uint64_t e = 0; e < ds_E; ++e) {
                const std::string ep = mp + "ffn.experts." + std::to_string(e) + ".";
                ts[ep + "w1.weight"] = {"BF16", {F, H}, bf16_rand_bytes(F * H, ms + 40 + uint32_t(e * 3), 0.08f)};
                ts[ep + "w3.weight"] = {"BF16", {F, H}, bf16_rand_bytes(F * H, ms + 41 + uint32_t(e * 3), 0.08f)};
                ts[ep + "w2.weight"] = {"BF16", {H, F}, bf16_rand_bytes(H * F, ms + 42 + uint32_t(e * 3), 0.08f)};
            }
        }
        const std::string last = "mtp." + std::to_string(ds_L - 1) + ".";
        ts[last + "norm.weight"] = {"BF16", {H}, bf16_rand_bytes(H, ds0 + 901, 0.05f, 1.0f)};
        ts[last + "markov_head.embed.weight"] = {"BF16", {V, ds_rank}, bf16_rand_bytes(V * ds_rank, ds0 + 902, 0.08f)};
        ts[last + "markov_head.head.weight"] = {"BF16", {V, ds_rank}, bf16_rand_bytes(V * ds_rank, ds0 + 903, 0.08f)};
        ts[last + "confidence_head.proj.weight"] = {"BF16", {1, H + ds_rank},
                                                    bf16_rand_bytes(H + ds_rank, ds0 + 904, 0.08f)};
    }

    write_safetensors(dir / "model.safetensors", ts);
    std::ofstream(dir / "fitq_manifest.json")
        << "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
           "\"meta\":{\"names\":{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"},\"partial\":null},"
           "\"tensors\":{"
        << man_tensors << "}}";
    return dir.string();
}

}  // namespace tqllm_test
