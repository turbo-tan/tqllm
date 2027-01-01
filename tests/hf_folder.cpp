// A Hugging Face checkpoint folder opened in place (src/core/hf): a tiny MiniMax-M3 EXL3 folder written here (one dense
// layer, trellis matrices, BF16 norms and embedding, tokenizer.json) must come back from gguf_open() in the engine's
// names: X3 tensors whose bytes are the X3Record + the shard's trellis / suh / svh bytes, norms as F32 1 + w, the
// embedding as a BF16 range of the shard, the tokenizer keys; a folder of an unmapped architecture is not a checkpoint.
#include "ds41_engram_norm.hpp"
#include "gguf.hpp"
#include "hf_arch.hpp"
#include "hf_folder.hpp"
#include "hf_test_util.hpp"
#include "os_file.hpp"
#include "safetensors.hpp"
#include "x3_record.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

using namespace tqllm;
namespace fs = std::filesystem;

namespace {
bool ok = true;
void check(bool c, const std::string & what) { if (!c) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ok = false; } }

using T = tqllm_test::SafetensorEntry;
using tqllm_test::write_safetensors;
using tqllm_test::pattern_bytes;
using tqllm_test::bf16_bytes;
using tqllm_test::f32_bytes;
using tqllm_test::f16_const_bytes;

void trellis(std::map<std::string, T> & ts, const std::string & m, uint64_t in, uint64_t out, uint8_t seed,
             uint64_t words = 32) {
    tqllm_test::add_pattern_trellis(ts, m, in, out, seed, words);
}

template <class Fn>
void expect_throw(Fn && fn, const std::string & what) {
    bool threw = false;
    try { fn(); } catch (const std::exception &) { threw = true; }
    check(threw, what);
}

void test_ds41_engram_norm_and_hf(const fs::path & base_dir) {
    // 1. Engram NFKD + diacritic strip + lower + whitespace collapse, added-token handling, primes, and multipliers.
    {
        // GPT-2 byte-level: U+0120 (\xc4\xa0) = 0x20, U+010A (\xc4\x8a) = '\n', UTF-8 bytes 0xC3 0xA9 (e-acute) = U+00C3 (\xc3\x83) + U+00A9 (\xc2\xa9).
        const std::vector<std::string> vocab = {
            "\xc4\xa0" "Caf\xc3\x83\xc2\xa9",         // " Cafe(acute)" (normal BPE)
            "cafe",                                    // "cafe" (normal BPE)
            "\xc4\xa0\xc4\x8a" "CAFE" "\xc4\xa0",     // " \nCAFE " (normal BPE)
            "<|eos|>",                                 // added special token
            "\xc4\xa0" "Caf\xc3\x83\xc2\xa9",         // added token (raw UTF-8, NOT GPT-2 byte-decoded)
        };
        const std::vector<uint8_t> is_added = {0, 0, 0, 1, 1};
        int32_t uniq = 0;
        const auto tmap = ds41_build_engram_token_map(vocab, is_added, uniq);
        check(tmap.size() == vocab.size() && uniq == 3, "engram token map collapses NFKD/case/ws equivalents and keeps raw added distinct");
        check(tmap[0] == tmap[1] && tmap[1] == tmap[2] && tmap[3] != tmap[0] && tmap[4] != tmap[0] && tmap[3] != tmap[4],
              "engram token map IDs match expected equivalence classes");
    }
    const auto primes = ds41_engram_head_primes(16, 4);
    check(primes == std::vector<uint64_t>({17, 19, 23, 29}), "engram head primes strictly ascending after base_vocab");
    check(ds41_engram_head_primes(1, 3) == std::vector<uint64_t>({2, 3, 5}), "engram head primes(1, 3) starts at 2");
    check(ds41_engram_head_primes(16, 0).empty(), "engram head primes(count=0) returns empty");
    const auto mult0 = ds41_engram_layer_multipliers(1, 3, 1000);
    const auto mult1 = ds41_engram_layer_multipliers(1, 3, 1000);
    const auto mult2 = ds41_engram_layer_multipliers(11, 3, 1000);
    check(mult0 == mult1 && mult0 != mult2 && mult0.size() == 3, "engram multipliers deterministic per layer");
    check(mult0 == std::vector<uint64_t>({7593627661414631ULL, 479593001838623ULL, 3563315849468963ULL}),
          "engram layer 1 multipliers match NumPy PCG64 golden values");
    check(mult2 == std::vector<uint64_t>({2698645173085479ULL, 5350443114832243ULL, 1515397336511097ULL}),
          "engram layer 11 multipliers match NumPy PCG64 golden values");
    for (uint64_t m : mult0) check((m & 1ULL) == 1ULL && m > 0, "engram multipliers are positive odd integers");

    // 2. Synthetic 2-layer DeepseekV41ForCausalLM EXL3 folder (sliced wo_a, stacked experts, Engram MXFP8).
    const fs::path d = base_dir / "ds41-exl3";
    fs::create_directories(d);
    const uint64_t H = 128, F = 128, V = 128, nh = 8, D = 32, qr = 128, og = 2, orank = 128, hc = 4, E = 4, edim = 32;
    const uint64_t ih = 4, idim = 32;
    {
        std::ofstream(d / "config.json") << R"({"architectures":["DeepseekV41ForCausalLM"],
"vocab_size":128,"hidden_size":128,"num_hidden_layers":2,"num_attention_heads":8,"head_dim":32,"qk_rope_head_dim":8,
"q_lora_rank":128,"o_groups":2,"o_lora_rank":128,"sliding_window":32,"max_position_embeddings":4096,
"rope_theta":10000,"compress_rope_theta":100000,"rms_norm_eps":1e-6,"hc_mult":4,"hc_sinkhorn_iters":10,"hc_eps":1e-6,
"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"moe_intermediate_size":128,
"routed_scaling_factor":1.0,"norm_topk_prob":true,"swiglu_limit":10.0,
"index_n_heads":4,"index_head_dim":32,"index_topk":8,"candidate_block_size":4,"candidate_topk_blocks":8,"candidate_source_layer_id":0,
"compress_ratios":[1,0],"kv_source_layer_ids":[0],"index_source_layer_ids":[0],
"engram_layer_ids":[1],"engram_max_ngram_size":3,"engram_n_heads":2,"engram_head_dim":32,
"engram_pad_token_id":2,"engram_vocab_size":16,"bos_token_id":0,"eos_token_id":1,"pad_token_id":2})";
        std::ofstream(d / "tokenizer.json") << R"({"model":{"vocab":{"a":3,"b":4,"ab":5,"Caf\u00e9":6,"cafe":7},"merges":["a b"]},
"added_tokens":[{"id":0,"content":"<bos>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<pad>","special":true}]})";
        std::ofstream(d / "tokenizer_config.json") << R"({"bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>"})";
        std::ofstream(d / "chat_template.jinja") << "{{ messages }}";

        std::map<std::string, T> ts;
        ts["embed.weight"] = {"BF16", {V, H}, pattern_bytes(V * H * 2, 13)};
        ts["norm.weight"] = {"BF16", {H}, bf16_bytes(std::vector<float>(H, 1.0f))};
        trellis(ts, "head", H, V, 19);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            ts[p + "attn_norm.weight"] = {"BF16", {H}, bf16_bytes(std::vector<float>(H, 1.0f))};
            ts[p + "ffn_norm.weight"] = {"BF16", {H}, bf16_bytes(std::vector<float>(H, 1.0f))};
            trellis(ts, p + "attn.wq_a", H, qr, uint8_t(21 + l));
            ts[p + "attn.q_norm.weight"] = {"BF16", {qr}, bf16_bytes(std::vector<float>(qr, 1.0f))};
            trellis(ts, p + "attn.wq_b", qr, nh * D, uint8_t(25 + l));
            ts[p + "attn.wkv.weight"] = {"F16", {D, H}, f16_const_bytes(D * H, 0x3800u)};
            ts[p + "attn.kv_norm.weight"] = {"BF16", {D}, bf16_bytes(std::vector<float>(D, 1.0f))};
            ts[p + "attn.attn_sink"] = {"F32", {nh}, f32_bytes(std::vector<float>(nh, 0.0f))};
            for (uint64_t gr = 0; gr < og; ++gr)
                trellis(ts, p + "attn.wo_a.slice." + std::to_string(gr), (nh * D) / og, orank, uint8_t(30 + l * 4 + gr));
            trellis(ts, p + "attn.wo_b", og * orank, H, uint8_t(40 + l));
            for (const char * k : {"attn", "ffn"}) {
                const uint64_t mix = (2 + hc) * hc;
                ts[p + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, f32_bytes(std::vector<float>(mix * hc * H, 0.01f))};
                ts[p + "hc_" + k + "_base"] = {"F32", {mix}, f32_bytes(std::vector<float>(mix, 0.0f))};
                ts[p + "hc_" + k + "_scale"] = {"F32", {3}, f32_bytes({0.1f, 0.1f, 0.1f})};
            }
            if (l == 0) {
                ts[p + "attn.compressor.wkv.weight"] = {"F16", {D, H}, f16_const_bytes(D * H, 0x3800u)};
                ts[p + "attn.compressor.norm.weight"] = {"BF16", {D}, bf16_bytes(std::vector<float>(D, 1.0f))};
                ts[p + "attn.indexer.wk.weight"] = {"F16", {idim, D}, f16_const_bytes(idim * D, 0x3800u)};
                ts[p + "attn.indexer.k_norm.weight"] = {"BF16", {idim}, bf16_bytes(std::vector<float>(idim, 1.0f))};
                trellis(ts, p + "attn.indexer.wq_b", qr, ih * idim, 51);
                ts[p + "attn.indexer.weights_proj.weight"] = {"F16", {ih, H}, f16_const_bytes(ih * H, 0x3800u)};
            }
            if (l == 1) {
                ts[p + "engram.wkv.weight"] = {"F16", {H * (hc + 1), 4 * edim}, f16_const_bytes(H * (hc + 1) * 4 * edim, 0x3800u)};
                std::vector<float> kv(hc * H, 2.0f), qv(hc * H, 1.5f);
                qv[3] = -3.0f;
                ts[p + "engram.k_weight"] = {"F32", {hc, H}, f32_bytes(kv)};
                ts[p + "engram.q_weight"] = {"F32", {hc, H}, f32_bytes(qv)};
            }
            ts[p + "ffn.gate.weight"] = {"F16", {E, H}, f16_const_bytes(E * H, 0x3800u)};
            ts[p + "ffn.gate.bias"] = {"F32", {E}, f32_bytes(std::vector<float>(E, 0.0f))};
            trellis(ts, p + "ffn.shared_experts.w1", H, F, uint8_t(60 + l));
            trellis(ts, p + "ffn.shared_experts.w3", H, F, uint8_t(64 + l));
            trellis(ts, p + "ffn.shared_experts.w2", F, H, uint8_t(68 + l));
            for (uint64_t e = 0; e < E; ++e) {
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                trellis(ts, ep + "w1", H, F, uint8_t(80 + l * 16 + e * 3));
                trellis(ts, ep + "w3", H, F, uint8_t(81 + l * 16 + e * 3));
                trellis(ts, ep + "w2", F, H, uint8_t(82 + l * 16 + e * 3));
            }
        }
        write_safetensors(d / "model.safetensors", ts);

        // Engram MXFP8 table: 4 heads (primes 17 + 19 + 23 + 29 = 88 rows) x edim=32.
        const uint64_t erows = 17 + 19 + 23 + 29;
        std::vector<char> eq(erows * edim, 0x38);  // E4M3 0x38 = +1.0
        std::vector<char> es(erows * (edim / 32), char(127));  // E8M0 127 = 2^0 = 1.0
        // Row 5: E4M3 0x40 (+2.0), scale 129 (2^2 = 4.0) -> +8.0; element 7 = 0xB8 (-1.0) -> -4.0
        std::fill(eq.begin() + 5 * edim, eq.begin() + 6 * edim, char(0x40));
        eq[5 * edim + 7] = char(0xB8);
        es[5] = char(129);
        // Row 70: E4M3 0x3C (+1.5), scale 126 (2^-1 = 0.5) -> +0.75
        std::fill(eq.begin() + 70 * edim, eq.begin() + 71 * edim, char(0x3C));
        es[70] = char(126);
        std::map<std::string, T> ets;
        ets["layers.1.engram.embed.weight"] = {"F8_E4M3", {erows, edim}, std::move(eq)};
        ets["layers.1.engram.embed.scale"] = {"U8", {erows, edim / 32}, std::move(es)};
        write_safetensors(d / "ngram_embedding.safetensors", ets);
    }

    check(hf_folder_arch(d.string()) == "deepseek41", "DeepseekV41ForCausalLM detected as deepseek41");
    const GgufFile f = gguf_open(d.string());
    check(f.str("general.architecture") == "deepseek41", "ds41 HF architecture key");
    check(f.str("tokenizer.ggml.pre") == "joyai-llm", "ds41 HF pre-tokenizer");
    check(f.str("tokenizer.chat_template") == "{{ messages }}", "ds41 HF chat template loaded");
    check(f.tensors.count("blk.0.attn_output_a.slice.0.weight") && f.tensors.count("blk.0.attn_output_a.slice.1.weight"),
          "ds41 HF sliced attn_output_a mapped");

    // Check engram_gate == k * q.
    {
        const auto gb = f.read(f.tensors.at("blk.1.engram_gate.weight"));
        check(gb.size() == hc * H * 4, "ds41 HF engram_gate size");
        float g0 = 0.f, g3 = 0.f;
        std::memcpy(&g0, gb.data(), 4);
        std::memcpy(&g3, gb.data() + 3 * 4, 4);
        check(std::fabs(g0 - 3.0f) < 1e-6f && std::fabs(g3 - (-6.0f)) < 1e-6f, "ds41 HF engram_gate == k * q");
    }

    // Check stacked EXL3 make_slice(e) byte-identical to full f.read() slice.
    {
        const auto & exp_t = f.tensors.at("blk.0.ffn_gate_exps.weight");
        check(exp_t.type == GGML_X3 && exp_t.ne == std::vector<uint64_t>({H, F, E}) && bool(exp_t.make_slice),
              "ds41 HF stacked EXL3 experts provide make_slice");
        const auto whole = f.read(exp_t);
        const size_t per = whole.size() / size_t(E);
        check(per * size_t(E) == whole.size() && per == exp_t.bytes / size_t(E), "ds41 HF stacked EXL3 uniform slice size");
        for (uint64_t e = 0; e < E; ++e) {
            const auto sl = exp_t.make_slice(e);
            check(sl.size() == per && std::memcmp(sl.data(), whole.data() + size_t(e) * per, per) == 0,
                  "ds41 HF make_slice(e) matches full read byte-for-byte");
            check(bool(exp_t.read_slice_body), "ds41 HF stacked EXL3 provides read_slice_body");
            const size_t body_sz = per - sizeof(X3Record);
            std::vector<char> body(body_sz, 0);
            exp_t.read_slice_body(e, body.data(), body.size(), (e & 1u) != 0);
            check(std::memcmp(body.data(), sl.data() + sizeof(X3Record), body_sz) == 0,
                  "ds41 HF read_slice_body matches make_slice body byte-for-byte");
        }
        std::vector<char> bad(16, 0);
        expect_throw([&] { exp_t.read_slice_body(0, bad.data(), bad.size(), false); },
                     "read_slice_body rejects wrong destination size");
        expect_throw([&] { exp_t.read_slice_body(E, bad.data(), per - sizeof(X3Record), false); },
                     "read_slice_body rejects out-of-range expert index");
    }

    // Check Engram lazy MXFP8 gather (unsorted + duplicate rows) and raw GGML_MXFP8 gather parity.
    {
        const auto & et = f.tensors.at("per_layer_token_embd.weight");
        check(bool(et.gather) && bool(et.gather_raw) && et.gather_raw_type == GGML_MXFP8 &&
                  et.ne == std::vector<uint64_t>({edim, 88}),
              "ds41 HF Engram gather + gather_raw table shape");
        const std::vector<uint64_t> rows = {70, 5, 70, 0};
        std::vector<float> out(rows.size() * size_t(edim), -99.f);
        et.gather(rows, out.data());
        check(std::fabs(out[0 * edim + 0] - 0.75f) < 1e-6f &&
              std::fabs(out[1 * edim + 0] - 8.0f) < 1e-6f &&
              std::fabs(out[1 * edim + 7] - (-4.0f)) < 1e-6f &&
              std::fabs(out[2 * edim + 0] - 0.75f) < 1e-6f &&
              std::fabs(out[3 * edim + 0] - 1.0f) < 1e-6f,
              "ds41 HF Engram MXFP8 gather decodes unsorted + duplicate rows accurately");
        const size_t raw_b = size_t(edim) + size_t(edim) / 32u;
        std::vector<uint8_t> raw_unsorted(rows.size() * raw_b, 0xA5u);
        et.gather_raw(rows, raw_unsorted.data());
        check(raw_unsorted[0 * raw_b + 0] == 0x3Cu && raw_unsorted[0 * raw_b + edim] == 126u &&
              raw_unsorted[1 * raw_b + 0] == 0x40u && raw_unsorted[1 * raw_b + 7] == 0xB8u &&
              raw_unsorted[1 * raw_b + edim] == 129u &&
              std::memcmp(raw_unsorted.data() + 2 * raw_b, raw_unsorted.data() + 0 * raw_b, raw_b) == 0 &&
              raw_unsorted[3 * raw_b + 0] == 0x38u && raw_unsorted[3 * raw_b + edim] == 127u,
              "ds41 HF Engram gather_raw unsorted + duplicate packs exact E4M3 + E8M0 bytes");
        const std::vector<uint64_t> srows = {0, 5, 70};
        std::vector<uint8_t> raw_sorted(srows.size() * raw_b, 0x5Au);
        et.gather_raw(srows, raw_sorted.data());
        check(std::memcmp(raw_sorted.data() + 0 * raw_b, raw_unsorted.data() + 3 * raw_b, raw_b) == 0 &&
              std::memcmp(raw_sorted.data() + 1 * raw_b, raw_unsorted.data() + 1 * raw_b, raw_b) == 0 &&
              std::memcmp(raw_sorted.data() + 2 * raw_b, raw_unsorted.data() + 0 * raw_b, raw_b) == 0,
              "ds41 HF Engram gather_raw sorted fast-path matches unsorted path byte-for-byte");
    }

    // 3. Multi-module padded Engram shard + parallel (>64 requests, >=256 distinct rows) gather regression test.
    // Module 0 has logical rows = 272 (primes 61+67+71+73) stored in a padded shard of 288 rows (+16 padding rows);
    // Module 1 has logical rows = 272 starting at logical cursor 272 (NOT physical 288!).
    {
        const fs::path pd = base_dir / "ds41-padded-engram";
        fs::create_directories(pd);
        std::ofstream(pd / "config.json") << R"({"architectures":["DeepseekV41ForCausalLM"],
"vocab_size":128,"hidden_size":128,"num_hidden_layers":2,"num_attention_heads":8,"head_dim":32,"qk_rope_head_dim":8,
"q_lora_rank":128,"o_groups":2,"o_lora_rank":128,"sliding_window":32,"max_position_embeddings":4096,
"rope_theta":10000,"compress_rope_theta":100000,"rms_norm_eps":1e-6,"hc_mult":4,"hc_sinkhorn_iters":10,"hc_eps":1e-6,
"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"moe_intermediate_size":128,
"routed_scaling_factor":1.0,"norm_topk_prob":true,"swiglu_limit":10.0,
"index_n_heads":4,"index_head_dim":32,"index_topk":8,"candidate_block_size":4,"candidate_topk_blocks":8,"candidate_source_layer_id":0,
"compress_ratios":[1,0],"kv_source_layer_ids":[0],"index_source_layer_ids":[0],
"engram_layer_ids":[0,1],"engram_max_ngram_size":3,"engram_n_heads":2,"engram_head_dim":32,
"engram_pad_token_id":2,"engram_vocab_size":60,"bos_token_id":0,"eos_token_id":1,"pad_token_id":2})";
        fs::copy_file(d / "tokenizer.json", pd / "tokenizer.json");
        fs::copy_file(d / "tokenizer_config.json", pd / "tokenizer_config.json");
        fs::copy_file(d / "chat_template.jinja", pd / "chat_template.jinja");
        // Reuse model.safetensors tensors plus layer 0 engram weights.
        std::map<std::string, T> ts;
        ts["embed.weight"] = {"BF16", {V, H}, pattern_bytes(V * H * 2, 13)};
        ts["norm.weight"] = {"BF16", {H}, bf16_bytes(std::vector<float>(H, 1.0f))};
        trellis(ts, "head", H, V, 19);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            ts[p + "attn_norm.weight"] = {"BF16", {H}, bf16_bytes(std::vector<float>(H, 1.0f))};
            ts[p + "ffn_norm.weight"] = {"BF16", {H}, bf16_bytes(std::vector<float>(H, 1.0f))};
            trellis(ts, p + "attn.wq_a", H, qr, uint8_t(21 + l));
            ts[p + "attn.q_norm.weight"] = {"BF16", {qr}, bf16_bytes(std::vector<float>(qr, 1.0f))};
            trellis(ts, p + "attn.wq_b", qr, nh * D, uint8_t(25 + l));
            ts[p + "attn.wkv.weight"] = {"F16", {D, H}, f16_const_bytes(D * H, 0x3800u)};
            ts[p + "attn.kv_norm.weight"] = {"BF16", {D}, bf16_bytes(std::vector<float>(D, 1.0f))};
            ts[p + "attn.attn_sink"] = {"F32", {nh}, f32_bytes(std::vector<float>(nh, 0.0f))};
            for (uint64_t gr = 0; gr < og; ++gr)
                trellis(ts, p + "attn.wo_a.slice." + std::to_string(gr), (nh * D) / og, orank, uint8_t(30 + l * 4 + gr));
            trellis(ts, p + "attn.wo_b", og * orank, H, uint8_t(40 + l));
            for (const char * k : {"attn", "ffn"}) {
                const uint64_t mix = (2 + hc) * hc;
                ts[p + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, f32_bytes(std::vector<float>(mix * hc * H, 0.01f))};
                ts[p + "hc_" + k + "_base"] = {"F32", {mix}, f32_bytes(std::vector<float>(mix, 0.0f))};
                ts[p + "hc_" + k + "_scale"] = {"F32", {3}, f32_bytes({0.1f, 0.1f, 0.1f})};
            }
            if (l == 0) {
                ts[p + "attn.compressor.wkv.weight"] = {"F16", {D, H}, f16_const_bytes(D * H, 0x3800u)};
                ts[p + "attn.compressor.norm.weight"] = {"BF16", {D}, bf16_bytes(std::vector<float>(D, 1.0f))};
                ts[p + "attn.indexer.wk.weight"] = {"F16", {idim, D}, f16_const_bytes(idim * D, 0x3800u)};
                ts[p + "attn.indexer.k_norm.weight"] = {"BF16", {idim}, bf16_bytes(std::vector<float>(idim, 1.0f))};
                trellis(ts, p + "attn.indexer.wq_b", qr, ih * idim, 51);
                ts[p + "attn.indexer.weights_proj.weight"] = {"F16", {ih, H}, f16_const_bytes(ih * H, 0x3800u)};
            }
            ts[p + "engram.wkv.weight"] = {"F16", {H * (hc + 1), 4 * edim}, f16_const_bytes(H * (hc + 1) * 4 * edim, 0x3800u)};
            ts[p + "engram.k_weight"] = {"F32", {hc, H}, f32_bytes(std::vector<float>(hc * H, 1.0f))};
            ts[p + "engram.q_weight"] = {"F32", {hc, H}, f32_bytes(std::vector<float>(hc * H, 1.0f))};
            ts[p + "ffn.gate.weight"] = {"F16", {E, H}, f16_const_bytes(E * H, 0x3800u)};
            ts[p + "ffn.gate.bias"] = {"F32", {E}, f32_bytes(std::vector<float>(E, 0.0f))};
            trellis(ts, p + "ffn.shared_experts.w1", H, F, uint8_t(60 + l));
            trellis(ts, p + "ffn.shared_experts.w3", H, F, uint8_t(64 + l));
            trellis(ts, p + "ffn.shared_experts.w2", F, H, uint8_t(68 + l));
            for (uint64_t e = 0; e < E; ++e) {
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                trellis(ts, ep + "w1", H, F, uint8_t(80 + l * 16 + e * 3));
                trellis(ts, ep + "w3", H, F, uint8_t(81 + l * 16 + e * 3));
                trellis(ts, ep + "w2", F, H, uint8_t(82 + l * 16 + e * 3));
            }
        }
        write_safetensors(pd / "model.safetensors", ts);

        // Logical rows: primes(60, 8) = {61,67,71,73} (272) for module 0, {79,83,89,97} (348) for module 1.
        // Pad shard 0 to lrows0 + 16 rows (+16 poison rows) to verify logical row_cursor ignores trailing padding.
        const uint64_t lrows0 = 61 + 67 + 71 + 73;
        const uint64_t lrows1 = 79 + 83 + 89 + 97;
        const uint64_t phys0 = lrows0 + 16;
        std::vector<char> eq0(phys0 * edim, char(0x38)), es0(phys0, char(127));  // +1.0
        std::fill(eq0.begin() + lrows0 * edim, eq0.end(), char(0xBC));           // padding poison = -1.5
        std::vector<char> eq1(lrows1 * edim, char(0x40)), es1(lrows1, char(128));  // +2.0 * 2.0 = +4.0
        // Mark row 0 of module 1 distinctively: E4M3 0x3C (+1.5) * E8M0 129 (4.0) = +6.0.
        std::fill(eq1.begin(), eq1.begin() + edim, char(0x3C));
        es1[0] = char(129);
        std::map<std::string, T> ets;
        ets["layers.0.engram.embed.weight"] = {"F8_E4M3", {phys0, edim}, std::move(eq0)};
        ets["layers.0.engram.embed.scale"] = {"U8", {phys0, 1}, std::move(es0)};
        ets["layers.1.engram.embed.weight"] = {"F8_E4M3", {lrows1, edim}, std::move(eq1)};
        ets["layers.1.engram.embed.scale"] = {"U8", {lrows1, 1}, std::move(es1)};
        write_safetensors(pd / "ngram_embedding.safetensors", ets);

        const GgufFile pf = gguf_open(pd.string());
        const auto & et = pf.tensors.at("per_layer_token_embd.weight");
        check(et.ne == std::vector<uint64_t>({edim, lrows0 + lrows1}), "padded multi-module Engram uses logical row total");
        // Gather >256 distinct rows + duplicates spanning both modules (triggers parallel AutoJoin path).
        std::vector<uint64_t> req;
        req.reserve(320);
        for (uint64_t r = 0; r < 150; ++r) req.push_back(lrows0 - 1 - r);        // module 0 (descending)
        for (uint64_t r = 0; r < 150; ++r) req.push_back(lrows0 + r);            // module 1 (starts at logical lrows0!)
        for (uint64_t r = 0; r < 20; ++r) req.push_back(lrows0 + (r % 5));       // duplicates in module 1
        std::vector<float> out(req.size() * size_t(edim), -99.f);
        et.gather(req, out.data());
        bool padded_ok = true;
        for (size_t i = 0; i < req.size(); ++i) {
            const float want = req[i] < lrows0 ? 1.0f : (req[i] == lrows0 ? 6.0f : 4.0f);
            for (uint64_t c = 0; c < edim; ++c) {
                if (std::fabs(out[i * size_t(edim) + size_t(c)] - want) > 1e-6f) padded_ok = false;
            }
        }
        check(padded_ok, "padded multi-module parallel Engram gather maps logical offsets without reading padding rows");

        // 3b. Multi-shard Engram discovery (official 1214 layout: separate model-00047/00048-of-00048.safetensors,
        // no ngram_embedding.safetensors).
        {
            const fs::path sd = base_dir / "ds41-split-engram";
            fs::create_directories(sd);
            for (const char * fn : {"config.json", "tokenizer.json", "tokenizer_config.json",
                                    "chat_template.jinja", "model.safetensors"})
                fs::copy_file(pd / fn, sd / fn);
            std::map<std::string, T> s0, s1;
            s0["layers.0.engram.embed.weight"] = ets.at("layers.0.engram.embed.weight");
            s0["layers.0.engram.embed.scale"] = ets.at("layers.0.engram.embed.scale");
            s1["layers.1.engram.embed.weight"] = ets.at("layers.1.engram.embed.weight");
            s1["layers.1.engram.embed.scale"] = ets.at("layers.1.engram.embed.scale");
            write_safetensors(sd / "model-00047-of-00048.safetensors", s0);
            write_safetensors(sd / "model-00048-of-00048.safetensors", s1);
            const GgufFile sf = gguf_open(sd.string());
            const auto & set = sf.tensors.at("per_layer_token_embd.weight");
            check(set.ne == et.ne, "split-shard Engram preserves logical row shape");
            std::vector<float> sout(req.size() * size_t(edim), -99.f);
            set.gather(req, sout.data());
            check(sout == out, "split-shard parallel Engram gather matches single-file gather bit-identically");
        }

        // 3c. Non-periodic per-row byte patterns spanning >6 4 KiB pages (straddling 4 KiB boundaries),
        // exercising count==0, count==1 on exact straddling rows, strictly-sorted fast path, unsorted+duplicates
        // multi-batch page dedup across boundaries (32/33/128/129), 3-thread concurrency, and OOB + pool recovery.
        {
            auto mix64 = [](uint64_t x) -> uint64_t {
                x += 0x9E3779B97F4A7C15ull;
                x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
                x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
                return x ^ (x >> 31);
            };
            // Independent scalar MXFP8 (E4M3 x E8M0) reference covering subnormals, +-0.0, normals, and max finite.
            auto ref_e4m3 = [](uint8_t b) -> float {
                const float sign = (b & 0x80u) ? -1.0f : 1.0f;
                const uint32_t exp = (b >> 3) & 0x0Fu;
                const uint32_t man = b & 0x07u;
                if (exp == 0x0Fu && man == 0x07u) return std::numeric_limits<float>::quiet_NaN();
                if (exp == 0u) return sign * std::ldexp(float(man), -9);
                return sign * std::ldexp(float(8u + man), int(exp) - 10);
            };
            auto ref_e8m0 = [](uint8_t b) -> float {
                if (b == 0xFFu) return std::numeric_limits<float>::quiet_NaN();
                return std::ldexp(1.0f, int(b) - 127);
            };
            // Valid non-NaN E4M3 codes exercising +0, -0, positive/negative subnormals, normals, and +-max finite (448).
            static constexpr uint8_t kAllE4M3[16] = {
                0x00, 0x80, 0x01, 0x81, 0x07, 0x87, 0x08, 0x38,
                0x3A, 0x3C, 0x3E, 0x40, 0xB8, 0xBC, 0x7E, 0xFE,
            };
            auto row_qbyte = [&](uint64_t local, uint64_t c, uint64_t seed) -> uint8_t {
                return kAllE4M3[mix64((local << 16) ^ (c << 4) ^ seed) & 15u];
            };
            auto row_sbyte = [&](uint64_t local, uint64_t g, uint64_t seed) -> uint8_t {
                return uint8_t(118u + (mix64((local << 10) ^ (g << 3) ^ (seed * 17u)) % 21u));  // 2^-9 .. 2^+11
            };

            const fs::path ud = base_dir / "ds41-unique-engram";
            fs::create_directories(ud);
            for (const char * fn : {"config.json", "tokenizer.json", "tokenizer_config.json",
                                    "chat_template.jinja", "model.safetensors"})
                fs::copy_file(pd / fn, ud / fn);
            auto fill_unique = [&](uint64_t rows_n, uint64_t seed, std::vector<char> & q, std::vector<char> & s) {
                q.resize(rows_n * edim);
                s.resize(rows_n);
                for (uint64_t r = 0; r < rows_n; ++r) {
                    s[r] = char(row_sbyte(r, 0, seed));
                    for (uint64_t c = 0; c < edim; ++c) q[r * edim + c] = char(row_qbyte(r, c, seed));
                }
            };
            auto want_val = [&](uint64_t g_row, uint64_t c) -> float {
                const bool m1 = g_row >= lrows0;
                const uint64_t local = m1 ? (g_row - lrows0) : g_row;
                const uint64_t seed = m1 ? 3u : 1u;
                return ref_e4m3(row_qbyte(local, c, seed)) * ref_e8m0(row_sbyte(local, 0, seed));
            };
            auto row_bits_match = [&](const float * got_row, uint64_t g_row) -> bool {
                for (uint64_t c = 0; c < edim; ++c) {
                    const float w = want_val(g_row, c);
                    if (std::memcmp(&got_row[size_t(c)], &w, sizeof(float)) != 0) return false;
                }
                return true;
            };
            std::vector<char> uq0, us0, uq1, us1;
            fill_unique(phys0, 1u, uq0, us0);
            fill_unique(lrows1, 3u, uq1, us1);
            std::map<std::string, T> uets;
            uets["layers.0.engram.embed.weight"] = {"F8_E4M3", {phys0, edim}, std::move(uq0)};
            uets["layers.0.engram.embed.scale"] = {"U8", {phys0, 1}, std::move(us0)};
            uets["layers.1.engram.embed.weight"] = {"F8_E4M3", {lrows1, edim}, std::move(uq1)};
            uets["layers.1.engram.embed.scale"] = {"U8", {lrows1, 1}, std::move(us1)};
            const fs::path ufile = ud / "ngram_embedding.safetensors";
            write_safetensors(ufile, uets);
            const auto uidx = safetensors_index_file(ufile);
            // Locate actual 4 KiB weight-straddling rows from the file's real byte offsets.
            std::vector<uint64_t> straddle_rows;
            auto find_straddles = [&](const std::string & name, uint64_t base_r, uint64_t count_r, uint64_t row_b) {
                const uint64_t beg = uidx.at(name).begin;
                for (uint64_t r = 0; r < count_r; ++r) {
                    const uint64_t off = beg + r * row_b;
                    if ((off / os::kDirectIoAlign) != ((off + row_b - 1u) / os::kDirectIoAlign))
                        straddle_rows.push_back(base_r + r);
                }
            };
            find_straddles("layers.0.engram.embed.weight", 0, lrows0, edim);
            find_straddles("layers.1.engram.embed.weight", lrows0, lrows1, edim);
            check(!straddle_rows.empty(), "engram unique table has true 4 KiB weight-straddling rows");

            const GgufFile uf = gguf_open(ud.string());
            const auto & uet = uf.tensors.at("per_layer_token_embd.weight");
            const uint64_t total_r = lrows0 + lrows1;
            const size_t raw_b = size_t(edim) + 1u;
            auto row_raw_match = [&](const uint8_t * got_raw, uint64_t g_row) -> bool {
                const bool m1 = g_row >= lrows0;
                const uint64_t local = m1 ? (g_row - lrows0) : g_row;
                const uint64_t seed = m1 ? 3u : 1u;
                for (uint64_t c = 0; c < edim; ++c)
                    if (got_raw[size_t(c)] != row_qbyte(local, c, seed)) return false;
                return got_raw[size_t(edim)] == row_sbyte(local, 0, seed);
            };
            // count == 0 no-op for both gather and gather_raw.
            uet.gather({}, nullptr);
            uet.gather_raw({}, nullptr);
            // 1-row gather & gather_raw on boundaries + actual 4 KiB weight-straddling rows.
            std::vector<uint64_t> singles = {0, lrows0 - 1, lrows0, total_r - 1};
            for (uint64_t sr : straddle_rows) singles.push_back(sr);
            for (uint64_t r : singles) {
                std::vector<float> one(size_t(edim), -99.f);
                std::vector<uint8_t> one_raw(raw_b, 0xA5u);
                uet.gather({r}, one.data());
                uet.gather_raw({r}, one_raw.data());
                check(row_bits_match(one.data(), r), "engram unique 1-row gather matches exact FP32 bits");
                check(row_raw_match(one_raw.data(), r), "engram unique 1-row gather_raw matches exact bytes");
            }
            // Boundary sizes: 32 (1-batch), 33 (verify <=4-ring fanout), 128, 129 (full-ring fanout),
            // both strictly-sorted and unsorted, for both gather and gather_raw.
            for (size_t sz : {size_t(32), size_t(33), size_t(128), size_t(129)}) {
                std::vector<uint64_t> sorted_q(sz), unsort_q(sz);
                for (size_t i = 0; i < sz; ++i) sorted_q[i] = (i * (total_r - 1u)) / (sz - 1u);
                for (size_t i = 0; i < sz; ++i) unsort_q[i] = sorted_q[sz - 1u - i];
                std::vector<float> so(sz * size_t(edim), -99.f), uo(sz * size_t(edim), -99.f);
                std::vector<uint8_t> sr(sz * raw_b, 0x5Au), ur(sz * raw_b, 0xA5u);
                uet.gather(sorted_q, so.data());
                uet.gather(unsort_q, uo.data());
                uet.gather_raw(sorted_q, sr.data());
                uet.gather_raw(unsort_q, ur.data());
                bool ok_b = true;
                for (size_t i = 0; i < sz; ++i) {
                    if (!row_bits_match(so.data() + i * size_t(edim), sorted_q[i]) ||
                        !row_bits_match(uo.data() + i * size_t(edim), unsort_q[i]) ||
                        !row_raw_match(sr.data() + i * raw_b, sorted_q[i]) ||
                        !row_raw_match(ur.data() + i * raw_b, unsort_q[i]))
                        ok_b = false;
                }
                check(ok_b, "engram boundary batch size (sorted + unsorted) matches FP32 and raw bytes");
            }
            // Full table unsorted + duplicates (>600 unique rows across multiple batches and 4 KiB page straddles).
            std::vector<uint64_t> all_req;
            all_req.reserve(size_t(total_r) + 64);
            for (uint64_t i = 0; i < total_r; ++i) all_req.push_back((i * 197u + 13u) % total_r);
            for (uint64_t i = 0; i < 64; ++i) all_req.push_back((i * 7u) % total_r);
            std::vector<float> all_out(all_req.size() * size_t(edim), -99.f);
            std::vector<uint8_t> all_raw(all_req.size() * raw_b, 0xA5u);
            uet.gather(all_req, all_out.data());
            uet.gather_raw(all_req, all_raw.data());
            bool all_exact = true;
            for (size_t i = 0; i < all_req.size(); ++i) {
                if (!row_bits_match(all_out.data() + i * size_t(edim), all_req[i]) ||
                    !row_raw_match(all_raw.data() + i * raw_b, all_req[i]))
                    all_exact = false;
            }
            check(all_exact, "engram multi-batch 4 KiB page-dedup gather & gather_raw match every unique row");
            // Concurrent 3-thread gather + gather_raw: 1 single-batch fast-path + 2 multi-batch threads on run_mu_.
            std::atomic<bool> conc_ok{true};
            std::thread t0([&] {
                std::vector<uint64_t> q = singles;
                std::vector<float> o(q.size() * size_t(edim));
                for (int it = 0; it < 20; ++it) {
                    uet.gather(q, o.data());
                    for (size_t i = 0; i < q.size(); ++i)
                        if (!row_bits_match(o.data() + i * size_t(edim), q[i])) conc_ok = false;
                }
            });
            auto run_multi = [&] {
                std::vector<uint8_t> o(all_req.size() * raw_b);
                for (int it = 0; it < 4; ++it) {
                    uet.gather_raw(all_req, o.data());
                    if (std::memcmp(o.data(), all_raw.data(), o.size()) != 0) conc_ok = false;
                }
            };
            std::thread t1(run_multi), t2(run_multi);
            t0.join();
            t1.join();
            t2.join();
            check(conc_ok.load(), "engram concurrent 1-batch + dual multi-batch gather & gather_raw exact");
            // OOB on 1-row fast path AND multi-batch worker pool (both gather and gather_raw), followed by recovery.
            expect_throw([&] {
                std::vector<float> o(static_cast<size_t>(edim), 0.0f);
                uet.gather({total_r}, o.data());
            }, "engram gather rejects 1-row out-of-range");
            expect_throw([&] {
                std::vector<uint8_t> o(raw_b, 0u);
                uet.gather_raw({total_r}, o.data());
            }, "engram gather_raw rejects 1-row out-of-range");
            expect_throw([&] {
                std::vector<uint64_t> bad_req;
                bad_req.reserve(257);
                for (uint64_t r = 0; r < 256; ++r) bad_req.push_back(r);
                bad_req.push_back(total_r);
                std::vector<uint8_t> o(bad_req.size() * raw_b, 0u);
                uet.gather_raw(bad_req, o.data());
            }, "engram multi-batch worker pool propagates gather_raw out-of-range exception");
            std::vector<float> rec_out(all_req.size() * size_t(edim), -99.f);
            uet.gather(all_req, rec_out.data());
            check(std::memcmp(rec_out.data(), all_out.data(), rec_out.size() * sizeof(float)) == 0,
                  "engram worker pool stays healthy after multi-batch exception");

            // 3d. Multi-group MXFP8 (edim = 96, scale_cols = 3, >8 KiB scales, >300 KiB weights):
            // guarantees BOTH weight and scale 4 KiB page straddles + >64 pages in a single gather!
            const fs::path mgd = base_dir / "ds41-multigroup-engram";
            fs::create_directories(mgd);
            const uint64_t mg_edim = 96, mg_scols = 3;
            {
                std::string cfg_s;
                {
                    std::ifstream is(pd / "config.json");
                    cfg_s.assign(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
                }
                const auto p_hd = cfg_s.find("\"engram_head_dim\":32");
                const auto p_vs = cfg_s.find("\"engram_vocab_size\":60");
                check(p_hd != std::string::npos && p_vs != std::string::npos, "multigroup test config patch found");
                cfg_s.replace(p_hd, 20, "\"engram_head_dim\":96");
                cfg_s.replace(cfg_s.find("\"engram_vocab_size\":60"), 22, "\"engram_vocab_size\":400");
                std::ofstream(mgd / "config.json") << cfg_s;
            }
            for (const char * fn : {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"})
                fs::copy_file(pd / fn, mgd / fn);
            {
                std::map<std::string, T> mts = ts;
                for (int l = 0; l < 2; ++l) {
                    const std::string p = "layers." + std::to_string(l) + ".";
                    mts[p + "engram.wkv.weight"] = {"F16", {H * (hc + 1), 4 * mg_edim},
                                                    f16_const_bytes(H * (hc + 1) * 4 * mg_edim, 0x3800u)};
                }
                write_safetensors(mgd / "model.safetensors", mts);
            }
            // primes(400, 8) = {401,409,419,421} (1650) for mod 0, {431,433,439,443} (1746) for mod 1 -> 3396 rows.
            const uint64_t mg_r0 = 401 + 409 + 419 + 421;
            const uint64_t mg_r1 = 431 + 433 + 439 + 443;
            const uint64_t mg_tot = mg_r0 + mg_r1;
            auto fill_mg = [&](uint64_t rows_n, uint64_t seed, std::vector<char> & q, std::vector<char> & s) {
                q.resize(rows_n * mg_edim);
                s.resize(rows_n * mg_scols);
                for (uint64_t r = 0; r < rows_n; ++r) {
                    for (uint64_t g = 0; g < mg_scols; ++g) s[r * mg_scols + g] = char(row_sbyte(r, g, seed));
                    for (uint64_t c = 0; c < mg_edim; ++c) q[r * mg_edim + c] = char(row_qbyte(r, c, seed));
                }
            };
            auto mg_bits_match = [&](const float * got_row, uint64_t g_row) -> bool {
                const bool m1 = g_row >= mg_r0;
                const uint64_t local = m1 ? (g_row - mg_r0) : g_row;
                const uint64_t seed = m1 ? 11u : 7u;
                for (uint64_t g = 0; g < mg_scols; ++g) {
                    const float sc_f = ref_e8m0(row_sbyte(local, g, seed));
                    for (uint64_t j = 0; j < 32; ++j) {
                        const uint64_t c = g * 32 + j;
                        const float w = ref_e4m3(row_qbyte(local, c, seed)) * sc_f;
                        if (std::memcmp(&got_row[size_t(c)], &w, sizeof(float)) != 0) return false;
                    }
                }
                return true;
            };
            std::vector<char> mq0, ms0, mq1, ms1;
            fill_mg(mg_r0, 7u, mq0, ms0);
            fill_mg(mg_r1, 11u, mq1, ms1);
            std::map<std::string, T> mets;
            mets["layers.0.engram.embed.weight"] = {"F8_E4M3", {mg_r0, mg_edim}, std::move(mq0)};
            mets["layers.0.engram.embed.scale"] = {"U8", {mg_r0, mg_scols}, std::move(ms0)};
            mets["layers.1.engram.embed.weight"] = {"F8_E4M3", {mg_r1, mg_edim}, std::move(mq1)};
            mets["layers.1.engram.embed.scale"] = {"U8", {mg_r1, mg_scols}, std::move(ms1)};
            const fs::path mfile = mgd / "ngram_embedding.safetensors";
            write_safetensors(mfile, mets);
            const auto midx = safetensors_index_file(mfile);
            std::vector<uint64_t> scale_straddles, weight_straddles;
            auto find_mg = [&](const std::string & name, uint64_t base_r, uint64_t count_r, uint64_t row_b,
                               std::vector<uint64_t> & dst) {
                const uint64_t beg = midx.at(name).begin;
                for (uint64_t r = 0; r < count_r; ++r) {
                    const uint64_t off = beg + r * row_b;
                    if ((off / os::kDirectIoAlign) != ((off + row_b - 1u) / os::kDirectIoAlign))
                        dst.push_back(base_r + r);
                }
            };
            find_mg("layers.0.engram.embed.scale", 0, mg_r0, mg_scols, scale_straddles);
            find_mg("layers.1.engram.embed.scale", mg_r0, mg_r1, mg_scols, scale_straddles);
            find_mg("layers.0.engram.embed.weight", 0, mg_r0, mg_edim, weight_straddles);
            find_mg("layers.1.engram.embed.weight", mg_r0, mg_r1, mg_edim, weight_straddles);
            check(!scale_straddles.empty() && !weight_straddles.empty(),
                  "multigroup Engram table has both scale and weight 4 KiB page straddles");

            const GgufFile mf = gguf_open(mgd.string());
            const auto & mget = mf.tensors.at("per_layer_token_embd.weight");
            // 1-row and single-batch gathers on exact scale-straddling and weight-straddling rows.
            for (uint64_t sr : scale_straddles) {
                std::vector<float> one(size_t(mg_edim), -99.f);
                mget.gather({sr}, one.data());
                check(mg_bits_match(one.data(), sr), "multigroup 1-row scale-straddle gather exact FP32 bits");
            }
            std::vector<uint64_t> sb_q = scale_straddles;
            for (size_t i = 0; i < std::min<size_t>(8, weight_straddles.size()); ++i) sb_q.push_back(weight_straddles[i]);
            sb_q.push_back(0);
            sb_q.push_back(mg_tot - 1);
            std::vector<float> sb_out(sb_q.size() * size_t(mg_edim), -99.f);
            mget.gather(sb_q, sb_out.data());
            bool sb_ok = true;
            for (size_t i = 0; i < sb_q.size(); ++i)
                if (!mg_bits_match(sb_out.data() + i * size_t(mg_edim), sb_q[i])) sb_ok = false;
            check(sb_ok, "multigroup single-batch scale+weight straddle gather exact FP32 bits");
            // Large multi-batch gather & gather_raw (>1200 rows, >80 4 KiB pages) covering every straddle & module boundary.
            std::vector<uint64_t> big_q;
            big_q.reserve(1400);
            for (uint64_t r = 0; r < mg_tot; r += 3) big_q.push_back(r);
            for (uint64_t sr : scale_straddles) big_q.push_back(sr);
            for (uint64_t wr : weight_straddles) big_q.push_back(wr);
            std::vector<float> big_out(big_q.size() * size_t(mg_edim), -99.f);
            mget.gather(big_q, big_out.data());
            const size_t mg_raw_b = size_t(mg_edim + mg_scols);
            std::vector<uint8_t> big_raw(big_q.size() * mg_raw_b, 0xA5u);
            mget.gather_raw(big_q, big_raw.data());
            bool big_ok = true;
            for (size_t i = 0; i < big_q.size(); ++i) {
                if (!mg_bits_match(big_out.data() + i * size_t(mg_edim), big_q[i])) big_ok = false;
                const uint64_t gr = big_q[i];
                const bool m1 = gr >= mg_r0;
                const uint64_t local = m1 ? (gr - mg_r0) : gr;
                const uint64_t seed = m1 ? 11u : 7u;
                const uint8_t * rp = big_raw.data() + i * mg_raw_b;
                for (uint64_t c = 0; c < mg_edim; ++c)
                    if (rp[size_t(c)] != row_qbyte(local, c, seed)) big_ok = false;
                for (uint64_t g = 0; g < mg_scols; ++g)
                    if (rp[size_t(mg_edim + g)] != row_sbyte(local, g, seed)) big_ok = false;
            }
            check(big_ok, "multigroup >1200-row multi-batch Engram gather & gather_raw (scale+weight straddles) exact");
        }

        // 4. Malformed rejection checks:
        // 4a) Duplicate & unsorted engram_layer_ids rejected.
        for (const char * bad_ids : {"[1,1]", "[1,0]"}) {
            const fs::path bd = base_dir / (std::string("ds41-bad-ids-") + (bad_ids[3] == '1' ? "dup" : "unsort"));
            fs::create_directories(bd);
            std::string cfg_s;
            {
                std::ifstream in(pd / "config.json");
                cfg_s.assign(std::istreambuf_iterator<char>(in), {});
            }
            const size_t pos = cfg_s.find("\"engram_layer_ids\":[0,1]");
            cfg_s.replace(pos, 24, std::string("\"engram_layer_ids\":") + bad_ids);
            std::ofstream(bd / "config.json") << cfg_s;
            for (const char * fn : {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                    "model.safetensors", "ngram_embedding.safetensors"})
                fs::copy_file(pd / fn, bd / fn);
            expect_throw([&] { (void) gguf_open(bd.string()); },
                         std::string("rejects non-strictly-increasing engram_layer_ids ") + bad_ids);
        }
        // 4b) Truncated Engram shard (< logical rows) rejected.
        {
            const fs::path bd = base_dir / "ds41-trunc-engram";
            fs::create_directories(bd);
            for (const char * fn : {"config.json", "tokenizer.json", "tokenizer_config.json",
                                    "chat_template.jinja", "model.safetensors"})
                fs::copy_file(d / fn, bd / fn);
            std::map<std::string, T> bad_ets;
            bad_ets["layers.1.engram.embed.weight"] = {"F8_E4M3", {40, edim}, std::vector<char>(40 * edim, 0x38)};
            bad_ets["layers.1.engram.embed.scale"] = {"U8", {40, 1}, std::vector<char>(40, char(127))};
            write_safetensors(bd / "ngram_embedding.safetensors", bad_ets);
            expect_throw([&] { (void) gguf_open(bd.string()); }, "rejects Engram shard with fewer rows than logical table");
        }
        // 4c) <3D trellis, non-F16 suh/svh, and mixed-K stack (average bytes matches K=2.5) rejected.
        {
            const fs::path md = base_dir / "x3-malformed";
            fs::create_directories(md);
            std::ofstream(md / "config.json") << R"({"architectures":["SomethingElse"]})";
            std::map<std::string, T> mts;
            mts["bad2d.trellis"] = {"I16", {8, 8}, pattern_bytes(8 * 8 * 2, 1)};
            mts["bad2d.suh"] = {"F16", {128}, pattern_bytes(256, 2)};
            mts["bad2d.svh"] = {"F16", {128}, pattern_bytes(256, 3)};
            mts["bad2d.mul1"] = {"I32", {}, {'\x2d', '\xd1', '\xdc', '\x83'}};

            mts["badsuh.trellis"] = {"I16", {8, 8, 32}, pattern_bytes(8 * 8 * 32 * 2, 4)};
            mts["badsuh.suh"] = {"BF16", {128}, pattern_bytes(256, 5)};
            mts["badsuh.svh"] = {"F16", {128}, pattern_bytes(256, 6)};
            mts["badsuh.mul1"] = {"I32", {}, {'\x2d', '\xd1', '\xdc', '\x83'}};

            // Mixed-K stack: e0 words=32 (K=2), e1 words=48 (K=3) -> average words=40 (valid K=2.5!)
            trellis(mts, "mix0", 128, 128, 10, 32);
            trellis(mts, "mix1", 128, 128, 20, 48);
            trellis(mts, "mix65", 128, 128, 30, 104);  // 6.5 bits: no kernel reads it
            trellis(mts, "mix8", 128, 128, 40, 128);
            write_safetensors(md / "model.safetensors", mts);

            const HfFolder mh(md.string());
            expect_throw([&] { (void) mh.matrix("bad2d"); }, "rejects <3D X3 trellis tensor");
            expect_throw([&] { (void) mh.matrix("badsuh"); }, "rejects non-F16 suh tensor");
            expect_throw([&] { (void) mh.stack({"mix0", "mix1"}, /*require_uniform=*/true); },
                         "rejects mixed-K expert stack when require_uniform=true even if mean bytes match valid K");
            // Default require_uniform=false still permits mixed-K stacks (e.g. DSpark / MiniMax).
            const auto non_unif = mh.stack({"mix0", "mix1"}, /*require_uniform=*/false);
            check(non_unif.type == GGML_X3 && non_unif.ne == std::vector<uint64_t>({128, 128, 2}),
                  "stack(require_uniform=false) still allows mixed-K stacks");
            check(!non_unif.slot_bytes && !non_unif.slice_layouts, "stack without pad_mixed keeps each expert's own size");

            // pad_mixed: every expert reads into one slot size, the slot names its own width, make_slice stays compact.
            const auto pad = mh.stack({"mix0", "mix1"}, /*require_uniform=*/false, /*pad_mixed=*/true);
            check(pad.slot_bytes == x3_padded_slot_bytes(128, 128, 48) && !pad.uniform_slices && pad.bytes == non_unif.bytes &&
                      pad.slice_layouts && *pad.slice_layouts == std::vector<uint8_t>({4, 6}),
                  "pad_mixed: slots of the widest expert, widths per expert");
            for (uint64_t e = 0; e < 2; ++e) {
                const auto rec = pad.make_slice(e);
                const uint32_t words = e ? 48 : 32;
                const size_t tb = x3_trellis_bytes(128, 128, words);
                for (bool direct : {false, true}) {
                    std::vector<char> slot(size_t(pad.slot_bytes), char(0x5a));
                    pad.read_slice_body(e, slot.data(), slot.size(), direct);
                    check(x3_padded_slot_held(slot.data(), slot.size(), 128, 128) == words, "padded slot names its expert's width");
                    const char * body = rec.data() + sizeof(X3Record);
                    check(!std::memcmp(slot.data() + x3_slot_trellis_offset(128, 128), body, tb) &&
                              !std::memcmp(slot.data() + x3_slot_suh_offset(), body + tb, 256) &&
                              !std::memcmp(slot.data() + x3_slot_svh_offset(128), body + tb + 256, 256),
                          "padded slot holds the expert's trellis, suh and svh");
                }
            }
            check(*mh.stack({"mix0", "mix8"}, false, true).slice_layouts == std::vector<uint8_t>({4, 16}), "pad_mixed: 8 bits beside 2 bits");
            expect_throw([&] { (void) mh.stack({"mix65", "mix8"}, false, true); }, "pad_mixed refuses a width without a kernel, also beside 8 bits");
            std::vector<char> small(size_t(pad.slot_bytes) - 128);
            expect_throw([&] { pad.read_slice_body(0, small.data(), small.size(), false); }, "padded slot of the wrong size is refused");
            const auto same = mh.stack({"mix0", "mix0"}, /*require_uniform=*/false, /*pad_mixed=*/true);
            check(same.uniform_slices && !same.slot_bytes && !same.slice_layouts, "pad_mixed leaves a uniform stack as it was");
            // a slot that was never filled, or belongs to another shape, holds nothing
            std::vector<char> empty(size_t(pad.slot_bytes), 0);
            check(!x3_padded_slot_held(empty.data(), empty.size(), 128, 128), "an empty slot holds no width");
            pad.read_slice_body(0, empty.data(), empty.size(), false);
            check(!x3_padded_slot_held(empty.data(), empty.size(), 128, 256), "a slot of another shape holds no width");
            for (uint32_t w = 16; w <= 96; w += 8)
                check(!x3_padded_slot_words(128, 128, x3_trellis_bytes(128, 128, w) + 512), "a uniform body is never a padded slot");

            // 4d) Multi-part disjoint O_DIRECT X3 read_slice_part (uniform + padded mixed-K, >= 512 KiB trellis -> 6 parts).
            {
                const fs::path pd2 = base_dir / "x3-multipart";
                fs::create_directories(pd2);
                std::ofstream(pd2 / "config.json") << R"({"architectures":["SomethingElse"]})";
                std::map<std::string, T> p2ts;
                trellis(p2ts, "u0", 512, 512, 31, 32);  // 512 KiB trellis (> 6 * 68 KiB)
                trellis(p2ts, "u1", 512, 512, 47, 32);
                trellis(p2ts, "m1", 512, 512, 63, 48);  // 768 KiB trellis
                write_safetensors(pd2 / "model.safetensors", p2ts);

                const HfFolder ph(pd2.string());
                const auto unif_t = ph.stack({"u0", "u1"}, /*require_uniform=*/true);
                const auto pad_t = ph.stack({"u0", "m1"}, /*require_uniform=*/false, /*pad_mixed=*/true);
                check(bool(unif_t.read_slice_part) && bool(pad_t.read_slice_part),
                      "X3 stacks expose multi-part read_slice_part");

                auto verify_parts = [&](const GgufTensor & st, uint64_t e, const char * label) {
                    const int rows = int(st.ne[1]), cols = int(st.ne[0]);
                    const size_t body_sz = st.slot_bytes
                        ? size_t(st.slot_bytes)
                        : size_t(st.bytes / st.ne[2] - sizeof(X3Record));
                    std::vector<char> ref(body_sz, char(0x3C));
                    st.read_slice_body(e, ref.data(), ref.size(), false);
                    for (int np : {1, 2, 4, 6}) {
                        for (bool direct : {false, true}) {
                            std::vector<char> got(body_sz, char(0xA5));
                            if (np > 1) {
                                std::vector<std::thread> ths;
                                ths.reserve(size_t(np));
                                for (int p = 0; p < np; ++p) {
                                    ths.emplace_back([&, p]() {
                                        st.read_slice_part(e, p, np, got.data(), got.size(), direct);
                                    });
                                }
                                for (auto & th : ths) th.join();
                            } else {
                                st.read_slice_part(e, 0, 1, got.data(), got.size(), direct);
                            }
                            if (st.slot_bytes) {
                                const uint32_t w_ref = x3_padded_slot_held(ref.data(), ref.size(), rows, cols);
                                const uint32_t w_got = x3_padded_slot_held(got.data(), got.size(), rows, cols);
                                const size_t tr_off = x3_slot_trellis_offset(rows, cols);
                                const size_t tb = x3_trellis_bytes(rows, cols, w_ref);
                                const bool match = w_got == w_ref && w_ref > 0 &&
                                    std::memcmp(got.data(), ref.data(), X3_SLOT_HEADER) == 0 &&
                                    std::memcmp(got.data() + x3_slot_suh_offset(), ref.data() + x3_slot_suh_offset(), size_t(cols) * 2u) == 0 &&
                                    std::memcmp(got.data() + x3_slot_svh_offset(cols), ref.data() + x3_slot_svh_offset(cols), size_t(rows) * 2u) == 0 &&
                                    std::memcmp(got.data() + tr_off, ref.data() + tr_off, tb) == 0;
                                check(match, std::string(label) + " np=" + std::to_string(np) + (direct ? " direct" : " buffered"));
                            } else {
                                check(got == ref, std::string(label) + " np=" + std::to_string(np) + (direct ? " direct" : " buffered"));
                            }
                        }
                    }
                };
                for (uint64_t e = 0; e < 2; ++e) {
                    verify_parts(unif_t, e, "X3 uniform read_slice_part");
                    verify_parts(pad_t, e, "X3 padded read_slice_part");
                }
                // Small-trellis single-part fallback (128x128 words=32/48 -> 4/6 KiB trellis < 6 * 68 KiB).
                verify_parts(pad, 1, "X3 small-trellis read_slice_part");
                // Trailing suh/svh placed after trellis in file order -> exercises trailing_scales (scale_part = n_parts - 1).
                {
                    const fs::path pd_tr = base_dir / "x3-trailing-scales";
                    fs::create_directories(pd_tr);
                    std::ofstream(pd_tr / "config.json") << R"({"architectures":["SomethingElse"]})";
                    std::map<std::string, T> raw_ts;
                    trellis(raw_ts, "u0", 512, 512, 83, 32);
                    trellis(raw_ts, "m1", 512, 512, 97, 48);
                    std::vector<std::pair<std::string, T>> ordered;
                    for (const char * pfx : {"u0", "m1"}) {
                        for (const char * sfx : {".trellis", ".suh", ".svh", ".mul1"}) {
                            const std::string k = std::string(pfx) + sfx;
                            ordered.emplace_back(k, raw_ts.at(k));
                        }
                    }
                    std::string hdr = "{";
                    uint64_t off = 0;
                    for (const auto & [nm, ent] : ordered) {
                        if (hdr.size() > 1) hdr += ",";
                        hdr += "\"" + nm + "\":{\"dtype\":\"" + ent.dtype + "\",\"shape\":[";
                        for (size_t i = 0; i < ent.shape.size(); ++i) hdr += (i ? "," : "") + std::to_string(ent.shape[i]);
                        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ent.data.size()) + "]}";
                        off += ent.data.size();
                    }
                    hdr += "}";
                    while (hdr.size() % 8) hdr += " ";
                    std::ofstream o(pd_tr / "model.safetensors", std::ios::binary);
                    const uint64_t hn = hdr.size();
                    o.write(reinterpret_cast<const char *>(&hn), 8);
                    o.write(hdr.data(), std::streamsize(hdr.size()));
                    for (const auto & [nm, ent] : ordered) { (void)nm; o.write(ent.data.data(), std::streamsize(ent.data.size())); }
                    o.close();
                    const HfFolder pht(pd_tr.string());
                    verify_parts(pht.stack({"u0"}, /*require_uniform=*/true), 0, "X3 trailing-scales uniform");
                    verify_parts(pht.stack({"u0", "m1"}, /*require_uniform=*/false, /*pad_mixed=*/true), 1, "X3 trailing-scales padded");
                }
                // Cross-shard suh/svh (different ReadFile from trellis) still matches byte-for-byte across n_parts.
                {
                    const fs::path pd3 = base_dir / "x3-cross-shard";
                    fs::create_directories(pd3);
                    std::ofstream(pd3 / "config.json") << R"({"architectures":["SomethingElse"]})";
                    std::ofstream(pd3 / "model.safetensors.index.json") << R"({"weight_map":{
"t0.trellis":"model-00001-of-00002.safetensors","t0.mul1":"model-00001-of-00002.safetensors",
"t0.suh":"model-00002-of-00002.safetensors","t0.svh":"model-00002-of-00002.safetensors"}})";
                    std::map<std::string, T> tr_shard, sc_shard;
                    std::map<std::string, T> full_ts;
                    trellis(full_ts, "t0", 512, 512, 71, 32);
                    tr_shard["t0.trellis"] = full_ts.at("t0.trellis");
                    tr_shard["t0.mul1"] = full_ts.at("t0.mul1");
                    sc_shard["t0.suh"] = full_ts.at("t0.suh");
                    sc_shard["t0.svh"] = full_ts.at("t0.svh");
                    write_safetensors(pd3 / "model-00001-of-00002.safetensors", tr_shard);
                    write_safetensors(pd3 / "model-00002-of-00002.safetensors", sc_shard);
                    const HfFolder ph3(pd3.string());
                    const auto cs_t = ph3.stack({"t0"}, /*require_uniform=*/true);
                    verify_parts(cs_t, 0, "X3 cross-shard read_slice_part");
                }
                std::vector<char> tmp(size_t(unif_t.bytes / 2u - sizeof(X3Record)), 0);
                expect_throw([&] { unif_t.read_slice_part(0, -1, 6, tmp.data(), tmp.size(), false); },
                             "X3 read_slice_part rejects negative part_idx");
                expect_throw([&] { unif_t.read_slice_part(0, 6, 6, tmp.data(), tmp.size(), false); },
                             "X3 read_slice_part rejects part_idx >= n_parts");
                expect_throw([&] { unif_t.read_slice_part(0, 0, 0, tmp.data(), tmp.size(), false); },
                             "X3 read_slice_part rejects n_parts <= 0");
                expect_throw([&] { unif_t.read_slice_part(2, 0, 2, tmp.data(), tmp.size(), false); },
                             "X3 read_slice_part rejects out-of-range expert index");
            }
        }
    }
}

void test_mxfp4_multipart(const fs::path & base_dir) {
    // Non-periodic deterministic byte generator so every row has distinct weight and scale bytes
    // (catches any ignored or miscomputed row0 offset).
    auto nonperiodic = [](size_t n, uint32_t seed) {
        std::vector<char> out(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t x = uint32_t(i) * 0x9E3779B1u ^ seed;
            x ^= x >> 16;
            x *= 0x27D4EB2Du;
            out[i] = char((x ^ (x >> 15)) & 0xFFu);
        }
        return out;
    };
    auto make_mxfp4_ref = [](const std::vector<char> & w, const std::vector<char> & sc, uint64_t rows, uint64_t nb) {
        std::vector<char> ref(size_t(rows * nb * 17u));
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t b = 0; b < nb; ++b) {
                const auto * src = reinterpret_cast<const uint8_t *>(w.data()) + (r * nb + b) * 16u;
                auto * o = reinterpret_cast<uint8_t *>(ref.data()) + (r * nb + b) * 17u;
                o[0] = uint8_t(sc[size_t(r * nb + b)]);
                for (int k = 0; k < 8; ++k) {
                    const uint8_t a = src[k];
                    const uint8_t c = src[8 + k];
                    o[1 + 2 * k]     = uint8_t((a & 0x0Fu) | ((c & 0x0Fu) << 4));
                    o[1 + 2 * k + 1] = uint8_t((a >> 4)    | (c & 0xF0u));
                }
            }
        }
        return ref;
    };

    // 1. Large 1024x1024 fixture: 512 B/row -> 512 KiB/expert; 6 concurrent uneven threads where 4 slices
    //    exceed the 64 KiB O_DIRECT threshold simultaneously and 2 stay buffered (< 64 KiB).
    const fs::path mxd = base_dir / "mxfp4-multipart";
    fs::create_directories(mxd);
    std::ofstream(mxd / "config.json") << R"({"architectures":["SomethingElse"]})";
    const uint64_t rows = 1024, cols = 1024, nb = cols / 32u;
    std::map<std::string, T> mx_ts;
    std::vector<std::vector<char>> refs;
    for (int e = 0; e < 2; ++e) {
        const auto w_bytes = nonperiodic(size_t(rows * (cols / 2u)), 17u + 31u * uint32_t(e));
        const auto s_bytes = nonperiodic(size_t(rows * nb), 91u + 13u * uint32_t(e));
        refs.push_back(make_mxfp4_ref(w_bytes, s_bytes, rows, nb));
        mx_ts["e" + std::to_string(e) + ".weight"] = {"U8", {rows, cols / 2u}, w_bytes};
        mx_ts["e" + std::to_string(e) + ".weight_scale"] = {"U8", {rows, nb}, s_bytes};
    }
    write_safetensors(mxd / "model.safetensors", mx_ts);
    const HfFolder mxh(mxd.string());
    const auto mxt = mxh.mxfp4_expert_list({"e0", "e1"});
    check(bool(mxt.read_slice_rows) && bool(mxt.read_slice_body),
          "mxfp4_expert_list exposes read_slice_rows and read_slice_body");
    const size_t row_b = size_t(nb * 17u);
    {
        std::vector<char> full_ref;
        full_ref.reserve(refs[0].size() + refs[1].size());
        full_ref.insert(full_ref.end(), refs[0].begin(), refs[0].end());
        full_ref.insert(full_ref.end(), refs[1].begin(), refs[1].end());
        check(mxt.make() == full_ref, "mxfp4_expert_list make matches concatenated scalar references");
    }
    for (uint64_t e = 0; e < 2; ++e) {
        check(mxt.make_slice(e) == refs[size_t(e)], "mxfp4_expert_list make_slice matches scalar reference");
        for (bool direct : {false, true}) {
            std::vector<char> body(rows * row_b, char(0x5A));
            mxt.read_slice_body(e, body.data(), body.size(), direct);
            check(body == refs[size_t(e)],
                  std::string("mxfp4_expert_list read_slice_body ") + (direct ? "direct" : "buffered"));

            // 6 concurrent uneven row slices covering [0, 1024): 4 slices >= 96 KiB (direct) + 2 slices = 32 KiB (buffered).
            std::vector<char> par(rows * row_b, char(0xA5));
            const std::vector<std::pair<uint64_t, uint64_t>> slices = {
                {0, 64}, {64, 192}, {256, 64}, {320, 256}, {576, 192}, {768, 256}
            };
            std::vector<std::thread> ths;
            for (const auto & [r0, nr] : slices) {
                ths.emplace_back([&, r0, nr]() {
                    mxt.read_slice_rows(e, r0, nr, par.data() + r0 * row_b, nr * row_b, direct);
                });
            }
            for (auto & th : ths) th.join();
            check(par == refs[size_t(e)],
                  std::string("mxfp4_expert_list 6-thread read_slice_rows ") + (direct ? "direct" : "buffered"));
        }
    }

    // 2. Odd block count (cols = 96, nb = 3) + zero-row no-op.
    mxt.read_slice_rows(0, rows, 0, nullptr, 0, true);
    {
        const fs::path mxo = base_dir / "mxfp4-odd-nb";
        fs::create_directories(mxo);
        std::ofstream(mxo / "config.json") << R"({"architectures":["SomethingElse"]})";
        const uint64_t orows = 37, ocols = 96, onb = ocols / 32u;
        const auto ow = nonperiodic(size_t(orows * (ocols / 2u)), 103u);
        const auto os = nonperiodic(size_t(orows * onb), 211u);
        const auto oref = make_mxfp4_ref(ow, os, orows, onb);
        std::map<std::string, T> ots;
        ots["o0.weight"] = {"U8", {orows, ocols / 2u}, ow};
        ots["o0.weight_scale"] = {"U8", {orows, onb}, os};
        write_safetensors(mxo / "model.safetensors", ots);
        const HfFolder pho(mxo.string());
        const auto to = pho.mxfp4_expert_list({"o0"});
        const size_t orow_b = size_t(onb * 17u);
        std::vector<char> got(size_t(orows) * orow_b, 0);
        to.read_slice_rows(0, 0, 13, got.data(), 13u * orow_b, true);
        to.read_slice_rows(0, 13, 24, got.data() + 13u * orow_b, 24u * orow_b, false);
        check(got == oref, "mxfp4_expert_list odd nb=3 read_slice_rows matches scalar reference");
    }

    // 3. Cross-shard weight/scale split.
    {
        const fs::path mxcs = base_dir / "mxfp4-cross-shard";
        fs::create_directories(mxcs);
        std::ofstream(mxcs / "config.json") << R"({"architectures":["SomethingElse"]})";
        std::ofstream(mxcs / "model.safetensors.index.json") << R"({"weight_map":{
"x0.weight":"model-00001-of-00002.safetensors","x0.weight_scale":"model-00002-of-00002.safetensors"}})";
        std::map<std::string, T> s1, s2;
        s1["x0.weight"] = mx_ts.at("e0.weight");
        s2["x0.weight_scale"] = mx_ts.at("e0.weight_scale");
        write_safetensors(mxcs / "model-00001-of-00002.safetensors", s1);
        write_safetensors(mxcs / "model-00002-of-00002.safetensors", s2);
        const HfFolder ph_cs(mxcs.string());
        const auto t_cs = ph_cs.mxfp4_expert_list({"x0"});
        std::vector<char> got(rows * row_b, 0);
        t_cs.read_slice_rows(0, 0, 384, got.data(), 384u * row_b, true);
        t_cs.read_slice_rows(0, 384, 640, got.data() + 384u * row_b, 640u * row_b, true);
        check(got == refs[0], "mxfp4_expert_list cross-shard read_slice_rows matches scalar reference");
    }

    // 4. Bounds, wraparound, and destination-size validation.
    std::vector<char> small_buf(64 * row_b, 0);
    expect_throw([&] { mxt.read_slice_rows(2, 0, 64, small_buf.data(), small_buf.size(), false); },
                 "mxfp4 read_slice_rows rejects out-of-range expert");
    expect_throw([&] { mxt.read_slice_rows(0, rows + 1, 0, nullptr, 0, false); },
                 "mxfp4 read_slice_rows rejects row0 > rows");
    expect_throw([&] { mxt.read_slice_rows(0, rows - 32, 64, small_buf.data(), small_buf.size(), false); },
                 "mxfp4 read_slice_rows rejects row0 + nrows > rows");
    expect_throw([&] { mxt.read_slice_rows(0, 1, std::numeric_limits<uint64_t>::max(), small_buf.data(), small_buf.size(), false); },
                 "mxfp4 read_slice_rows rejects uint64_t row0 + nrows wraparound");
    expect_throw([&] { mxt.read_slice_rows(0, 0, 0, small_buf.data(), 1, false); },
                 "mxfp4 read_slice_rows rejects nrows == 0 with non-zero dst_bytes");
    expect_throw([&] { mxt.read_slice_rows(0, 0, 64, small_buf.data(), small_buf.size() - 1, false); },
                 "mxfp4 read_slice_rows rejects mismatched dst_bytes");
    expect_throw([&] { mxt.read_slice_rows(0, 0, 64, nullptr, small_buf.size(), false); },
                 "mxfp4 read_slice_rows rejects null dst for nrows > 0");
}

int run_real_check(const std::string & exl3_dir, const std::string & gguf_path) {
    check(hf_folder_arch(exl3_dir) == "deepseek41", "--real EXL3 folder detected as deepseek41");
    const GgufFile hf = gguf_open(exl3_dir);
    check(hf.str("general.architecture") == "deepseek41" && int(hf.num("deepseek41.block_count")) == 40,
          "--real EXL3 40-layer metadata");
    const auto & g0 = hf.tensors.at("blk.0.ffn_gate_exps.weight");
    check(g0.type == GGML_X3 && g0.ne == std::vector<uint64_t>({5120, 2304, 384}) && bool(g0.make_slice),
          "--real EXL3 blk.0.ffn_gate_exps shape + make_slice");
    for (uint64_t e : {uint64_t(0), uint64_t(383)}) {
        const auto sl = g0.make_slice(e);
        X3Record rec{};
        std::memcpy(&rec, sl.data(), sizeof rec);
        check(x3_record_valid(rec) && rec.rows == 2304 && rec.cols == 5120 && rec.codec == X3_CODEC_MUL1,
              "--real EXL3 make_slice valid X3Record");
    }
    const auto & eng = hf.tensors.at("per_layer_token_embd.weight");
    const uint64_t edim = uint64_t(hf.num("deepseek41.embedding_length_per_layer_input"));
    check(bool(eng.gather) && bool(eng.gather_raw) && eng.gather_raw_type == GGML_MXFP8 &&
              eng.ne.size() == 2 && eng.ne[0] == edim && edim > 0, "--real EXL3 Engram gather + gather_raw table");
    std::vector<float> sample(4 * size_t(eng.ne[0]), 0.f);
    std::vector<uint8_t> sample_raw(4 * size_t(edim + edim / 32u), 0u);
    eng.gather({0, 17, 1024, eng.ne[1] - 1}, sample.data());
    eng.gather_raw({0, 17, 1024, eng.ne[1] - 1}, sample_raw.data());
    bool any_nz = false;
    for (float v : sample) {
        check(std::isfinite(v), "--real EXL3 Engram gathered value finite");
        if (v != 0.f) any_nz = true;
    }
    check(any_nz, "--real EXL3 Engram gathered values non-zero");

    if (!gguf_path.empty()) {
        const GgufFile g = gguf_open(gguf_path);
        check(hf.kv.at("deepseek41.engram.token_map").arr == g.kv.at("deepseek41.engram.token_map").arr,
              "--real EXL3 vs GGUF engram.token_map exact match (129280 entries)");
        check(hf.kv.at("deepseek41.ple.head_vocab_sizes").uarr == g.kv.at("deepseek41.ple.head_vocab_sizes").uarr,
              "--real EXL3 vs GGUF ple.head_vocab_sizes exact match");
        check(hf.kv.at("deepseek41.ple.head_offsets").uarr == g.kv.at("deepseek41.ple.head_offsets").uarr,
              "--real EXL3 vs GGUF ple.head_offsets exact match");
        check(hf.kv.at("deepseek41.ple.layer_multipliers").uarr == g.kv.at("deepseek41.ple.layer_multipliers").uarr,
              "--real EXL3 vs GGUF ple.layer_multipliers exact match");
        check(hf.kv.at("tokenizer.ggml.tokens").strs == g.kv.at("tokenizer.ggml.tokens").strs,
              "--real EXL3 vs GGUF tokenizer.ggml.tokens exact match");
        check(hf.kv.at("tokenizer.ggml.merges").strs == g.kv.at("tokenizer.ggml.merges").strs,
              "--real EXL3 vs GGUF tokenizer.ggml.merges exact match");
        check(uint32_t(hf.num("tokenizer.ggml.eos_token_id")) == uint32_t(g.num("tokenizer.ggml.eos_token_id")) &&
              uint32_t(hf.num("tokenizer.ggml.bos_token_id")) == uint32_t(g.num("tokenizer.ggml.bos_token_id")),
              "--real EXL3 vs GGUF BOS/EOS IDs exact match");
    }
    std::printf(ok ? "hf_folder --real: OK\n" : "hf_folder --real: FAILED\n");
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char ** argv) try {
    if (argc >= 3 && std::string(argv[1]) == "--real") {
        return run_real_check(argv[2], argc >= 4 ? argv[3] : "");
    }
    // DFlash2 HF target_layer_ids are zero-based layer outputs; dflash.target_layers is one-based (Muse taps 1,13,25,37,49).
    check(dflash2_target_layers_from_hf({1, 13, 25, 37, 49}) == std::vector<double>({2, 14, 26, 38, 50}),
          "dflash2 HF target_layer_ids map to one-based dflash.target_layers");
    expect_throw([] { (void)dflash2_target_layers_from_hf({-1}); }, "dflash2 negative target_layer_ids rejected");
    // #300: older Muse GGUF drafters stored the zero-based ids; Meta's file and other models stay as stored.
    check(dflash2_target_layers_from_gguf({1, 13, 25, 37, 49}, 6656) == std::vector<double>({2, 14, 26, 38, 50}),
          "dflash2 Muse GGUF with zero-based taps is corrected");
    check(dflash2_target_layers_from_gguf({2, 14, 26, 38, 50}, 6656) == std::vector<double>({2, 14, 26, 38, 50}),
          "dflash2 Muse GGUF with one-based taps is unchanged");
    check(dflash2_target_layers_from_gguf({1, 13, 25, 37, 49}, 2048) == std::vector<double>({1, 13, 25, 37, 49}),
          "dflash2 GGUF of another model is unchanged");
    const fs::path dir = fs::temp_directory_path() / ("tqllm-hf-folder-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    struct TempDirGuard {
        fs::path path;
        ~TempDirGuard() noexcept {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } temp_dir_guard{dir};
    const uint64_t H = 128, V = 128, hd = 128, ff = 128;
    {
        std::ofstream(dir / "config.json") << R"({"architectures":["MiniMaxM3SparseForConditionalGeneration"],
"quantization_config":{"quant_method":"exl3","version":"0.0.2"},
"text_config":{"num_hidden_layers":1,"num_local_experts":4,"vocab_size":128,"max_position_embeddings":4096,"hidden_size":128,
"dense_intermediate_size":128,"intermediate_size":128,"shared_intermediate_size":128,"num_attention_heads":1,"num_key_value_heads":1,
"head_dim":128,"rms_norm_eps":1e-6,"rotary_dim":64,"rope_theta":10000,"num_experts_per_tok":2,"n_shared_experts":1,
"routed_scaling_factor":1.0,"swiglu_alpha":1.702,"swiglu_limit":7.0}})";
        std::ofstream(dir / "tokenizer.json") << R"({"model":{"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},
"added_tokens":[{"id":3,"content":"<eos>","special":true}]})";
        std::ofstream(dir / "tokenizer_config.json") << R"({"eos_token":"<eos>"})";
        std::map<std::string, T> ts;
        const std::string P = "language_model.model.", s = P + "layers.0.";
        ts[P + "embed_tokens.weight"] = {"BF16", {V, H}, pattern_bytes(V * H * 2, 9)};
        ts[P + "norm.weight"] = {"BF16", {H}, bf16_bytes(std::vector<float>(H, 0.25f))};
        for (const char * n : {"input_layernorm", "post_attention_layernorm"}) ts[s + n + ".weight"] = {"BF16", {H}, bf16_bytes(std::vector<float>(H, -0.5f))};
        for (const char * n : {"self_attn.q_norm", "self_attn.k_norm"}) ts[s + n + ".weight"] = {"BF16", {hd}, bf16_bytes(std::vector<float>(hd, 0.f))};
        trellis(ts, "language_model.lm_head", H, V, 11);
        trellis(ts, s + "self_attn.q_proj", H, hd, 21);
        trellis(ts, s + "self_attn.k_proj", H, hd, 31);
        trellis(ts, s + "self_attn.v_proj", H, hd, 41);
        trellis(ts, s + "self_attn.o_proj", hd, H, 51);
        trellis(ts, s + "mlp.gate_proj", H, ff, 61);
        trellis(ts, s + "mlp.up_proj", H, ff, 71);
        trellis(ts, s + "mlp.down_proj", ff, H, 81);
        write_safetensors(dir / "model.safetensors", ts);
    }
    check(hf_folder(dir.string()), "a MiniMax EXL3 folder is a checkpoint folder");
    const GgufFile f = gguf_open(dir.string());
    check(f.str("general.architecture") == "minimax-m3", "engine architecture");
    check(uint32_t(f.num("minimax-m3.block_count")) == 1 && uint32_t(f.num("minimax-m3.expert_count")) == 4, "architecture keys");

    const auto & q = f.tensors.at("blk.0.attn_q.weight");
    check(q.type == GGML_X3 && q.ne == std::vector<uint64_t>{H, hd}, "q_proj is an X3 [in, out] tensor");
    const auto qb = f.read(q);
    X3Record rec;
    std::memcpy(&rec, qb.data(), sizeof rec);
    check(x3_record_valid(rec) && rec.rows == hd && rec.cols == H && rec.words == 32 && rec.codec == X3_CODEC_MUL1, "X3 record");
    const auto tr = pattern_bytes(H / 16 * hd / 16 * 32 * 2, 21), suh = pattern_bytes(H * 2, 22), svh = pattern_bytes(hd * 2, 23);
    check(qb.size() == sizeof rec + tr.size() + suh.size() + svh.size() &&
          std::memcmp(qb.data() + sizeof rec, tr.data(), tr.size()) == 0 &&
          std::memcmp(qb.data() + sizeof rec + tr.size(), suh.data(), suh.size()) == 0 &&
          std::memcmp(qb.data() + sizeof rec + tr.size() + suh.size(), svh.data(), svh.size()) == 0, "X3 bytes are the shard's bytes");

    const auto nb = f.read(f.tensors.at("blk.0.attn_norm.weight"));
    float n0; std::memcpy(&n0, nb.data(), 4);
    check(f.tensors.at("blk.0.attn_norm.weight").type == GGML_F32 && std::fabs(n0 - 0.5f) < 1e-6f, "norm stored as 1 + w in F32");
    const auto & e = f.tensors.at("token_embd.weight");
    check(e.type == GGML_BF16 && e.ne == std::vector<uint64_t>{H, V} && !e.built(), "embedding is a BF16 range of the shard");
    check(f.read(e) == pattern_bytes(V * H * 2, 9), "embedding bytes");
    check(f.tensors.count("blk.0.ffn_down.weight") && !f.tensors.count("blk.0.ffn_gate_inp.weight"), "a dense layer maps to the dense FFN");
    check(f.kv.at("tokenizer.ggml.tokens").strs.at(2) == "ab" && f.kv.at("tokenizer.ggml.merges").strs.at(0) == "a b" &&
          uint32_t(f.num("tokenizer.ggml.eos_token_id")) == 3, "tokenizer keys");

    {   // an exl3 matrix with 128-blocks of rows and columns reordered (the Qwen3.8-27B GDN value heads): trellis tiles, suh and
        // svh move with their blocks; a block that is not a whole Hadamard block (128) is refused
        const fs::path rd = dir / "reorder";
        fs::create_directories(rd);
        std::ofstream(rd / "config.json") << R"({"architectures":["SomethingElse"]})";
        std::map<std::string, T> ts; trellis(ts, "m", 256, 384, 77);
        write_safetensors(rd / "model.safetensors", ts);
        const HfFolder h(rd.string());
        HfBlockOrder rows; rows.block = 128; rows.offset = 128; rows.order = {1, 0};  // output rows 128..383: halves swapped
        HfBlockOrder cols; cols.block = 128; cols.offset = 0; cols.order = {1, 0};    // input cols: halves swapped
        GgufFile g; g.path = (rd / "model.safetensors").string();
        const auto out = g.read(h.matrix("m", rows, cols));
        const auto & tr = ts.at("m.trellis").data; const auto & su = ts.at("m.suh").data; const auto & sv = ts.at("m.svh").data;
        const size_t hdr = sizeof(X3Record), tile = 64, kt = 16, nt = 24;
        auto src_n = [](size_t n) { return n < 8 ? n : n < 16 ? n + 8 : n - 8; };
        auto src_k = [](size_t k) { return k < 8 ? k + 8 : k - 8; };
        bool same = out.size() == hdr + tr.size() + su.size() + sv.size();
        for (size_t k = 0; same && k < kt; ++k)
            for (size_t n = 0; n < nt; ++n)
                same = same && std::memcmp(out.data() + hdr + (k * nt + n) * tile, tr.data() + (src_k(k) * nt + src_n(n)) * tile, tile) == 0;
        for (size_t c = 0; same && c < 256; ++c) same = std::memcmp(out.data() + hdr + tr.size() + 2 * c, su.data() + 2 * (c < 128 ? c + 128 : c - 128), 2) == 0;
        for (size_t r = 0; same && r < 384; ++r) {
            const size_t sr = r < 128 ? r : r < 256 ? r + 128 : r - 128;
            same = std::memcmp(out.data() + hdr + tr.size() + su.size() + 2 * r, sv.data() + 2 * sr, 2) == 0;
        }
        check(same, "exl3 block reorder moves trellis tiles, suh and svh with their 128-blocks");
        HfBlockOrder bad; bad.block = 64; bad.order = {1, 0};
        bool refused = false;
        try { (void) h.matrix("m", bad, {}); } catch (const std::exception &) { refused = true; }
        check(refused, "exl3 blocks smaller than a Hadamard block are refused");
    }
    {   // an architecture with no map is not a checkpoint folder
        const fs::path other = dir / "other";
        fs::create_directories(other);
        std::ofstream(other / "config.json") << R"({"architectures":["SomethingElse"]})";
        check(!hf_folder(other.string()), "an unmapped architecture is not opened");
    }
    {   // os::ReadFile::read_direct_at & os::read_direct_batch: non-periodic page-unique data + poisoned buffers.
        auto fill_nonperiodic = [](std::vector<char> & buf, uint32_t seed) {
            for (size_t i = 0; i < buf.size(); ++i) {
                uint32_t x = uint32_t(i) * 0x9E3779B1u ^ (uint32_t(i >> 8) * 0x85EBCA77u) ^ seed;
                x ^= x >> 16;
                x *= 0x27D4EB2Du;
                buf[i] = char((x ^ (x >> 15)) & 0xFFu);
            }
        };
        auto all_byte = [](const char * p, size_t n, uint8_t v) {
            for (size_t i = 0; i < n; ++i)
                if (uint8_t(p[i]) != v) return false;
            return true;
        };
        constexpr size_t kPg = os::kDirectIoAlign;
        const fs::path df = dir / "direct.bin";
        const size_t total = 80 * 1024 + 317;
        std::vector<char> src(total);
        fill_nonperiodic(src, 0x13579BDFu);
        {
            std::ofstream os(df, std::ios::binary);
            os.write(src.data(), std::streamsize(src.size()));
        }
        os::ReadFile rf(df.string());
        check(rf.ok(), "read_direct_at: open temp file");
        // 1) Aligned 4 KiB offset, length, and destination pointer.
        std::vector<char> aligned_raw(16 * 1024 + kPg, char(0xA5));
        auto addr = reinterpret_cast<uintptr_t>(aligned_raw.data());
        char * aligned_dst = reinterpret_cast<char *>((addr + kPg - 1u) & ~uintptr_t(kPg - 1u));
        check(rf.read_direct_at(aligned_dst, 16 * 1024, kPg) == 16 * 1024 &&
              std::memcmp(aligned_dst, src.data() + kPg, 16 * 1024) == 0,
              "read_direct_at: aligned 16 KiB fast path exact");
        // 2) Unaligned offset, length, and destination across >64 KiB (both temporal and non-temporal).
        std::vector<char> unaligned(70 * 1024 + 13, char(0xA5));
        check(rf.read_direct_at(unaligned.data() + 3, 70 * 1024, 137, false) == 70 * 1024 &&
              std::memcmp(unaligned.data() + 3, src.data() + 137, 70 * 1024) == 0,
              "read_direct_at: unaligned >64 KiB temporal bounce path exact");
        std::fill(unaligned.begin(), unaligned.end(), char(0x5A));
        check(rf.read_direct_at(unaligned.data() + 3, 70 * 1024, 137, true) == 70 * 1024 &&
              std::memcmp(unaligned.data() + 3, src.data() + 137, 70 * 1024) == 0,
              "read_direct_at: unaligned >64 KiB non-temporal bounce path exact");
        // 3) EOF short read on odd-sized file.
        std::vector<char> tail(2048, char(0xA5));
        const uint64_t tail_off = total - 500;
        check(rf.read_direct_at(tail.data(), tail.size(), tail_off) == 500 &&
              std::memcmp(tail.data(), src.data() + tail_off, 500) == 0,
              "read_direct_at: EOF short read exact");

        // 4) os::read_direct_batch: >128 scattered 4 KiB ops across 2 files (exceeds io_uring QD=64 & entries=128),
        //    multi-page aligned reads + page-aligned EOF short read (tail_ops), single-attribute unaligned ops,
        //    got==nullptr, invalid descriptors, post-validation EISDIR isolation, unlinked/swapped-inode fallback,
        //    and 4-thread concurrent batches on a fresh ReadFile.
        const bool ring_avail = os::read_direct_batch_available();
        const bool rf_direct = rf.direct_io_available();
        const fs::path df2 = dir / "direct2.bin";
        const size_t total2 = 140 * kPg + 777;
        std::vector<char> src2(total2);
        fill_nonperiodic(src2, 0x2468ACE1u);
        {
            std::ofstream os(df2, std::ios::binary);
            os.write(src2.data(), std::streamsize(src2.size()));
        }
        os::ReadFile rf2(df2.string());
        check(rf2.ok(), "read_direct_batch: open second temp file");
        const bool rf2_direct = rf2.direct_io_available();
        check(os::read_direct_batch(nullptr, 0, nullptr), "read_direct_batch: empty batch succeeds");
        check(!os::read_direct_batch(nullptr, 1, nullptr), "read_direct_batch: null ops fails");

        constexpr size_t kBatchPages = 140;
        std::vector<char> pg_raw(kBatchPages * kPg + kPg, char(0xA5));
        auto paddr = reinterpret_cast<uintptr_t>(pg_raw.data());
        char * pg_buf = reinterpret_cast<char *>((paddr + kPg - 1u) & ~uintptr_t(kPg - 1u));
        std::vector<os::DirectReadOp> ops(kBatchPages);
        std::vector<int64_t> got(kBatchPages, -99);
        for (size_t i = 0; i < kBatchPages; ++i) {
            const bool use_f1 = (i % 5 == 0);
            const size_t pg = use_f1 ? ((i * 7u) % 20u) : ((i * 37u + 11u) % 140u);
            ops[i] = {use_f1 ? &rf : &rf2, pg_buf + i * kPg, kPg, uint64_t(pg) * kPg};
        }
        bool batch_used_async = false;
        check(os::read_direct_batch(ops.data(), ops.size(), got.data(), &batch_used_async),
              "read_direct_batch: 140 scattered 4 KiB ops across 2 files succeed");
        std::printf("hf_folder: read_direct_batch path=%s (ring_avail=%d direct_io=%d)\n",
                    batch_used_async ? "io_uring" : "fallback",
                    int(ring_avail), int(rf_direct && rf2_direct));
        if (ring_avail && rf_direct && rf2_direct) {
            check(batch_used_async, "read_direct_batch: ring path executed when io_uring and O_DIRECT are available");
        }
        bool batch_match = true;
        for (size_t i = 0; i < kBatchPages; ++i) {
            const auto & ref = (ops[i].file == &rf) ? src : src2;
            if (got[i] != int64_t(kPg) || std::memcmp(ops[i].dst, ref.data() + ops[i].offset, kPg) != 0)
                batch_match = false;
        }
        check(batch_match, "read_direct_batch: all 140 non-periodic pages match byte-for-byte");

        // Exact page-multiple file (8 * 4 KiB) for multi-page aligned reads and page-aligned EOF short read (tail_ops).
        const fs::path df3 = dir / "direct_exact.bin";
        std::vector<char> src3(8 * kPg);
        fill_nonperiodic(src3, 0xCAFEBABEu);
        {
            std::ofstream os(df3, std::ios::binary);
            os.write(src3.data(), std::streamsize(src3.size()));
        }
        os::ReadFile rf3(df3.string());
        check(rf3.ok(), "read_direct_batch: open exact-page file");
        std::memset(pg_buf, 0xA5, 24 * kPg);
        std::vector<os::DirectReadOp> mp = {
            {&rf3, pg_buf + 0 * kPg, 2 * kPg, 1u * kPg},   // aligned 8 KiB
            {&rf3, pg_buf + 2 * kPg, 4 * kPg, 2u * kPg},   // aligned 16 KiB
            {&rf3, pg_buf + 6 * kPg, 4 * kPg, 6u * kPg},   // aligned 16 KiB at off=6*4K -> 8 KiB short read (tail_ops!)
        };
        std::vector<int64_t> mp_got(mp.size(), -99);
        check(os::read_direct_batch(mp.data(), mp.size(), mp_got.data()) &&
              mp_got[0] == int64_t(2 * kPg) && mp_got[1] == int64_t(4 * kPg) && mp_got[2] == int64_t(2 * kPg) &&
              std::memcmp(pg_buf + 0 * kPg, src3.data() + 1 * kPg, 2 * kPg) == 0 &&
              std::memcmp(pg_buf + 2 * kPg, src3.data() + 2 * kPg, 4 * kPg) == 0 &&
              std::memcmp(pg_buf + 6 * kPg, src3.data() + 6 * kPg, 2 * kPg) == 0,
              "read_direct_batch: multi-page aligned + page-aligned EOF short read (tail_ops) exact");

        // Poison buffers before mixed test: single-attribute unaligned, >4K unaligned, 0B, odd-EOF, past-EOF,
        // invalid descriptors (bad_rf, nullptr file/dst, overflow offset), and post-validation EISDIR error isolation.
        std::memset(pg_buf, 0xA5, 16 * kPg);
        std::vector<char> unal_dst(20000, char(0xA5));
        os::ReadFile bad_rf((dir / "does-not-exist.bin").string());
        os::ReadFile dir_rf(dir.string());  // POSIX: open(dir) succeeds, read returns EISDIR (post-validation error)
        std::vector<os::DirectReadOp> mix = {
            {&rf2, pg_buf + 0 * kPg, kPg, 3u * kPg},                       // 0: aligned full page
            {&rf2, unal_dst.data() + 5, 5000, 173},                        // 1: all-3 unaligned (>4 KiB)
            {&rf2, pg_buf + 1 * kPg, 0, 0},                                // 2: zero-byte no-op on valid file
            {&rf2, pg_buf + 2 * kPg, kPg, 140u * kPg},                     // 3: aligned odd-EOF (777 B)
            {&rf2, pg_buf + 3 * kPg, kPg, 145u * kPg},                     // 4: aligned past-EOF (0 B)
            {&bad_rf, pg_buf + 4 * kPg, kPg, 0},                           // 5: invalid file (-1)
            {&rf, pg_buf + 5 * kPg, kPg, 10u * kPg},                       // 6: valid sibling after error
            {&rf2, pg_buf + 6 * kPg, kPg, 13u},                            // 7: ONLY offset unaligned
            {&rf2, pg_buf + 7 * kPg, 3000, 4u * kPg},                      // 8: ONLY bytes unaligned
            {&rf2, pg_buf + 8 * kPg + 7, kPg, 5u * kPg},                   // 9: ONLY dst unaligned
            {nullptr, pg_buf + 10 * kPg, kPg, 0},                          // 10: null file (-1)
            {&rf2, nullptr, kPg, 0},                                       // 11: null dst (-1)
            {&rf2, pg_buf + 11 * kPg, kPg, UINT64_MAX},                    // 12: overflow offset (-1)
            {nullptr, nullptr, 0, 0},                                      // 13: null file with 0 bytes (-1)
            {&dir_rf, pg_buf + 12 * kPg, kPg, 0},                          // 14: post-validation EISDIR (-1)
            {&rf2, pg_buf + 13 * kPg, kPg, 9u * kPg},                      // 15: valid sibling after EISDIR
        };
        std::vector<int64_t> mix_got(mix.size(), -99);
        const bool mix_ok = os::read_direct_batch(mix.data(), mix.size(), mix_got.data());
        check(!mix_ok && mix_got[0] == int64_t(kPg) && mix_got[1] == 5000 && mix_got[2] == 0 &&
              mix_got[3] == 777 && mix_got[4] == 0 && mix_got[5] == -1 && mix_got[6] == int64_t(kPg) &&
              mix_got[7] == int64_t(kPg) && mix_got[8] == 3000 && mix_got[9] == int64_t(kPg) &&
              mix_got[10] == -1 && mix_got[11] == -1 && mix_got[12] == -1 && mix_got[13] == -1 &&
              mix_got[14] == -1 && mix_got[15] == int64_t(kPg) &&
              std::memcmp(pg_buf + 0 * kPg, src2.data() + 3u * kPg, kPg) == 0 &&
              std::memcmp(unal_dst.data() + 5, src2.data() + 173, 5000) == 0 &&
              all_byte(pg_buf + 1 * kPg, kPg, 0xA5) &&
              std::memcmp(pg_buf + 2 * kPg, src2.data() + 140u * kPg, 777) == 0 &&
              all_byte(pg_buf + 4 * kPg, kPg, 0xA5) &&
              std::memcmp(pg_buf + 5 * kPg, src.data() + 10u * kPg, kPg) == 0 &&
              std::memcmp(pg_buf + 6 * kPg, src2.data() + 13u, kPg) == 0 &&
              std::memcmp(pg_buf + 7 * kPg, src2.data() + 4u * kPg, 3000) == 0 &&
              std::memcmp(pg_buf + 8 * kPg + 7, src2.data() + 5u * kPg, kPg) == 0 &&
              std::memcmp(pg_buf + 13 * kPg, src2.data() + 9u * kPg, kPg) == 0,
              "read_direct_batch: poisoned mixed/single-unaligned/error-isolation exact");

        // Non-empty batch with got == nullptr (both succeeding and failing).
        std::memset(pg_buf, 0xA5, 2 * kPg);
        os::DirectReadOp ok_ng[2] = {{&rf2, pg_buf, kPg, 7u * kPg}, {&rf, pg_buf + kPg, kPg, 2u * kPg}};
        check(os::read_direct_batch(ok_ng, 2, nullptr) &&
              std::memcmp(pg_buf, src2.data() + 7u * kPg, kPg) == 0 &&
              std::memcmp(pg_buf + kPg, src.data() + 2u * kPg, kPg) == 0,
              "read_direct_batch: got==nullptr succeeding batch exact");
        os::DirectReadOp fail_ng[2] = {{&bad_rf, pg_buf, kPg, 0}, {&rf2, pg_buf + kPg, kPg, 1u * kPg}};
        check(!os::read_direct_batch(fail_ng, 2, nullptr), "read_direct_batch: got==nullptr failing batch returns false");

        // Deterministic open_direct() == -1 / inode-swap fallback: replace file after opening ReadFile so
        // open_direct() rejects the new inode and read_direct_batch falls back to the original fd.
        {
            const fs::path swp = dir / "swap_inode.bin";
            std::vector<char> orig_d(2 * kPg), repl_d(2 * kPg);
            fill_nonperiodic(orig_d, 0x11112222u);
            fill_nonperiodic(repl_d, 0x99998888u);
            {
                std::ofstream os(swp, std::ios::binary);
                os.write(orig_d.data(), std::streamsize(orig_d.size()));
            }
            os::ReadFile swp_rf(swp.string());
            fs::remove(swp);
            {
                std::ofstream os(swp, std::ios::binary);
                os.write(repl_d.data(), std::streamsize(repl_d.size()));
            }
            std::memset(pg_buf, 0xA5, 2 * kPg);
            os::DirectReadOp swp_op = {&swp_rf, pg_buf, 2 * kPg, 0};
            int64_t swp_got = -99;
            bool swp_used_async = true;
            check(!swp_rf.direct_io_available() &&
                  os::read_direct_batch(&swp_op, 1, &swp_got, &swp_used_async) && !swp_used_async &&
                  swp_got == int64_t(2 * kPg) &&
                  std::memcmp(pg_buf, orig_d.data(), 2 * kPg) == 0,
                  "read_direct_batch: swapped inode refuses O_DIRECT and reads original inode via fallback");
        }

        // 4-thread concurrent read_direct_batch on a fresh ReadFile (exercises concurrent open_direct() + TLS rings).
        os::ReadFile rf2_mt(df2.string());
        std::atomic<bool> mt_ok{true};
        std::vector<std::thread> threads;
        for (int tid = 0; tid < 4; ++tid) {
            threads.emplace_back([&, tid] {
                constexpr size_t kN = 80;
                std::vector<char> raw(kN * kPg + kPg);
                auto a = reinterpret_cast<uintptr_t>(raw.data());
                char * buf = reinterpret_cast<char *>((a + kPg - 1u) & ~uintptr_t(kPg - 1u));
                std::vector<os::DirectReadOp> tops(kN);
                std::vector<int64_t> tgot(kN);
                for (int it = 0; it < 4; ++it) {
                    std::memset(buf, 0xA5, kN * kPg);
                    for (size_t i = 0; i < kN; ++i) {
                        const size_t pg = (size_t(tid) * 31u + size_t(it) * 19u + i * 13u) % 140u;
                        tops[i] = {&rf2_mt, buf + i * kPg, kPg, uint64_t(pg) * kPg};
                    }
                    if (!os::read_direct_batch(tops.data(), kN, tgot.data())) { mt_ok = false; return; }
                    for (size_t i = 0; i < kN; ++i) {
                        if (tgot[i] != int64_t(kPg) || std::memcmp(buf + i * kPg, src2.data() + tops[i].offset, kPg) != 0) {
                            mt_ok = false; return;
                        }
                    }
                }
            });
        }
        for (auto & th : threads) th.join();
        check(mt_ok.load(), "read_direct_batch: 4-thread concurrent poisoned io_uring batches exact");
    }
    {   // os::copy_nontemporal: exact payload & canary preservation across 64B cache-line alignments,
        // 128B/64B/tail remainders, null/self-copy, and overlapping ranges.
        constexpr size_t kMaxSz = 131072u + 128u;
        std::vector<uint8_t> src_raw(kMaxSz + 256u), dst_raw(kMaxSz + 384u);
        auto align64 = [](uint8_t * p) -> uint8_t * {
            const auto a = reinterpret_cast<uintptr_t>(p);
            return reinterpret_cast<uint8_t *>((a + 63u) & ~uintptr_t(63u));
        };
        uint8_t * src_base = align64(src_raw.data());
        uint8_t * dst_base = align64(dst_raw.data() + 64u);  // >= 64B leading canary
        for (size_t i = 0; i < kMaxSz + 128u; ++i) src_base[i] = uint8_t((i * 131u + 17u) & 0xffu);
        const size_t sizes[] = {
            0u, 1u, 31u, 32u, 63u, 64u, 65535u, 65536u,
            65536u + 1u, 65536u + 31u, 65536u + 32u, 65536u + 63u,
            65536u + 64u, 65536u + 95u, 65536u + 96u, 65536u + 127u,
            131072u + 45u,
        };
        const size_t doffs[] = {0u, 1u, 15u, 16u, 31u, 32u, 33u, 63u};
        const size_t soffs[] = {0u, 1u, 31u};
        bool nt_ok = true;
        for (size_t sz : sizes) {
            for (size_t doff : doffs) {
                const size_t soff = soffs[(sz + doff) % 3u];
                std::fill(dst_raw.begin(), dst_raw.end(), uint8_t(0xA5));
                uint8_t * dst = dst_base + doff;
                const size_t pre = size_t(dst - dst_raw.data());
                os::copy_nontemporal(dst, src_base + soff, sz);
                for (size_t i = 0; i < pre; ++i) if (dst_raw[i] != 0xA5u) nt_ok = false;
                if (sz > 0 && std::memcmp(dst, src_base + soff, sz) != 0) nt_ok = false;
                for (size_t i = pre + sz; i < dst_raw.size(); ++i) if (dst_raw[i] != 0xA5u) nt_ok = false;
            }
        }
        check(nt_ok, "os::copy_nontemporal: exact payload and canaries across 64B alignments and tails");
        // Null, zero-size, self-copy, and overlap guards.
        os::copy_nontemporal(nullptr, src_base, 70000u);
        os::copy_nontemporal(dst_base, nullptr, 70000u);
        std::vector<uint8_t> self(70000u);
        for (size_t i = 0; i < self.size(); ++i) self[i] = uint8_t((i * 29u + 7u) & 0xffu);
        const std::vector<uint8_t> snap = self;
        os::copy_nontemporal(self.data(), self.data(), 64u);
        os::copy_nontemporal(self.data(), self.data(), self.size());
        check(self == snap, "os::copy_nontemporal: self-copy no-op");
        os::copy_nontemporal(self.data() + 17u, self.data(), 66000u);
        std::vector<uint8_t> ref = snap;
        std::memmove(ref.data() + 17u, ref.data(), 66000u);
        check(self == ref, "os::copy_nontemporal: overlapping range falls back to memmove");
    }
    test_ds41_engram_norm_and_hf(dir);
    test_mxfp4_multipart(dir);
    std::printf(ok ? "hf_folder: OK\n" : "hf_folder: FAILED\n");
    return ok ? 0 : 1;
} catch (const std::exception & ex) { std::fprintf(stderr, "hf_folder: %s\n", ex.what()); return 1; }
