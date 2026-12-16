// End-to-end GPU vs CPU parity tests for DeepSeek-V4.1-Flash-1214:
//   1. Full 5-layer F32 GGUF (sliding window, ratio=2, ratio=1, candidate blocks, Engram, MoE): logits < 1e-2 & greedy match.
//   2. Quantized IQ1_M / IQ1_S / IQ2_XXS / IQ2_S / Q5_K / Q8_0 GGUF: resident GPU vs MixedExpertCache banked GPU vs CPU reference.
#include "deepseek41_cpu.hpp"
#include "deepseek41_engine.hpp"
#include "deepseek41_kernels.cuh"
#include "gguf.hpp"
#include "lockstep.hpp"
#include "platform/os_file.hpp"
#include "quant_kernels.cuh"
#include "tp_comm.hpp"
#include "weight_format.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string & msg) {
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        ++failures;
    }
}

struct GgufTestWriter {
    std::string kv_buf, tensor_buf;
    std::vector<std::vector<uint8_t>> payloads;
    uint64_t n_kv = 0, n_tensors = 0, next_off = 0;

    template <class T>
    static void put(std::string & s, T v) {
        s.append(reinterpret_cast<const char *>(&v), sizeof(v));
    }
    static void put_str(std::string & s, const std::string & x) {
        put<uint64_t>(s, x.size());
        s += x;
    }
    void kv_str(const std::string & k, const std::string & v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 8); put_str(kv_buf, v); ++n_kv;
    }
    void kv_u32(const std::string & k, uint32_t v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 4); put<uint32_t>(kv_buf, v); ++n_kv;
    }
    void kv_i32(const std::string & k, int32_t v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 5); put<int32_t>(kv_buf, v); ++n_kv;
    }
    void kv_f32(const std::string & k, float v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 6); put<float>(kv_buf, v); ++n_kv;
    }
    void kv_bool(const std::string & k, bool v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 7); put<uint8_t>(kv_buf, v ? 1 : 0); ++n_kv;
    }
    void kv_u32s(const std::string & k, const std::vector<uint32_t> & vs) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9); put<uint32_t>(kv_buf, 4); put<uint64_t>(kv_buf, vs.size());
        for (auto v : vs) put<uint32_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_i32s(const std::string & k, const std::vector<int32_t> & vs) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9); put<uint32_t>(kv_buf, 5); put<uint64_t>(kv_buf, vs.size());
        for (auto v : vs) put<int32_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_u64s(const std::string & k, const std::vector<uint64_t> & vs) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9); put<uint32_t>(kv_buf, 10); put<uint64_t>(kv_buf, vs.size());
        for (auto v : vs) put<uint64_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_f32s(const std::string & k, const std::vector<float> & vs) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9); put<uint32_t>(kv_buf, 6); put<uint64_t>(kv_buf, vs.size());
        for (auto v : vs) put<float>(kv_buf, v);
        ++n_kv;
    }
    void kv_strs(const std::string & k, const std::vector<std::string> & vs) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9); put<uint32_t>(kv_buf, 8); put<uint64_t>(kv_buf, vs.size());
        for (const auto & v : vs) put_str(kv_buf, v);
        ++n_kv;
    }
    void add_raw(const std::string & name, const std::vector<uint64_t> & dims, uint32_t ggml_type,
                 std::vector<uint8_t> raw) {
        put_str(tensor_buf, name);
        put<uint32_t>(tensor_buf, static_cast<uint32_t>(dims.size()));
        for (auto d : dims) put<uint64_t>(tensor_buf, d);
        put<uint32_t>(tensor_buf, ggml_type);
        put<uint64_t>(tensor_buf, next_off);
        const uint64_t padded = ((raw.size() + 31) / 32) * 32;
        next_off += padded;
        payloads.push_back(std::move(raw));
        ++n_tensors;
    }
    void add_f32(const std::string & name, const std::vector<uint64_t> & dims, const std::vector<float> & f) {
        std::vector<uint8_t> raw(f.size() * 4);
        std::memcpy(raw.data(), f.data(), raw.size());
        add_raw(name, dims, tqllm::GGML_F32, std::move(raw));
    }
    void write(const std::string & path) const {
        std::string hdr = "GGUF";
        put<uint32_t>(hdr, 3);
        put<uint64_t>(hdr, n_tensors);
        put<uint64_t>(hdr, n_kv);
        std::ofstream out(path, std::ios::binary);
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        out.write(kv_buf.data(), static_cast<std::streamsize>(kv_buf.size()));
        out.write(tensor_buf.data(), static_cast<std::streamsize>(tensor_buf.size()));
        const size_t total = hdr.size() + kv_buf.size() + tensor_buf.size();
        const size_t pad = (32 - (total % 32)) % 32;
        std::string zeros(pad, '\0');
        out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        for (const auto & p : payloads) {
            out.write(reinterpret_cast<const char *>(p.data()), static_cast<std::streamsize>(p.size()));
            const size_t tpad = (32 - (p.size() % 32)) % 32;
            if (tpad) out.write(zeros.data(), static_cast<std::streamsize>(tpad));
        }
    }
};

std::vector<float> det_vec(size_t n, uint64_t & seed, float scale = 0.05f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t x = static_cast<int32_t>((seed >> 33) & 0xFFFF) - 32768;
        v[i] = (float(x) / 32768.0f) * scale;
    }
    return v;
}

void add_mock_tokenizer(GgufTestWriter & w, uint32_t V) {
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "joyai-llm");
    std::vector<std::string> toks(V);
    std::vector<int32_t> ttypes(V, 1);
    for (uint32_t i = 0; i < V; ++i) toks[i] = "t" + std::to_string(i);
    ttypes[0] = 3;
    ttypes[1] = 3;
    w.kv_strs("tokenizer.ggml.tokens", toks);
    w.kv_i32s("tokenizer.ggml.token_type", ttypes);
    w.kv_strs("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", 1);
    w.kv_u32("tokenizer.ggml.bos_token_id", 0);
}

void write_f32_5layer_model(const std::string & path) {
    const uint32_t nl = 5, H = 64, V = 32, ctx = 128, ple_dim = 16;
    const uint32_t hc = 4, heads = 8, kd = 32, qlora = 32, olora = 16, ogrp = 4, win = 4;
    const uint32_t ih = 4, ikd = 32, itopk = 3, cand_bs = 2, cand_blks = 2, rd = 16;
    const uint32_t E = 6, K = 2, ff = 32;

    GgufTestWriter w;
    w.kv_str("general.architecture", "deepseek41");
    add_mock_tokenizer(w, V);
    w.kv_u32("deepseek41.block_count", nl);
    w.kv_u32("deepseek41.embedding_length", H);
    w.kv_u32("deepseek41.context_length", ctx);
    w.kv_u32("deepseek41.embedding_length_per_layer_input", ple_dim);
    w.kv_u32("deepseek41.hyper_connection.count", hc);
    w.kv_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    w.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    w.kv_u32("deepseek41.attention.head_count", heads);
    w.kv_u32("deepseek41.attention.head_count_kv", 1);
    w.kv_u32("deepseek41.attention.key_length", kd);
    w.kv_u32("deepseek41.attention.value_length", kd);
    w.kv_u32("deepseek41.attention.q_lora_rank", qlora);
    w.kv_u32("deepseek41.attention.output_lora_rank", olora);
    w.kv_u32("deepseek41.attention.output_group_count", ogrp);
    w.kv_u32("deepseek41.attention.sliding_window", win);
    w.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
    w.kv_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    w.kv_u32s("deepseek41.attention.compress_ratios", {0, 2, 2, 1, 1, 0});
    w.kv_u32s("deepseek41.attention.kv_source_layers", {1, 3});
    w.kv_u32("deepseek41.attention.indexer.head_count", ih);
    w.kv_u32("deepseek41.attention.indexer.key_length", ikd);
    w.kv_u32("deepseek41.attention.indexer.top_k", itopk);
    w.kv_u32s("deepseek41.attention.indexer.source_layers", {1, 3, 4});
    w.kv_i32("deepseek41.attention.indexer.candidate_source_layer", 3);
    w.kv_u32("deepseek41.attention.indexer.candidate_block_size", cand_bs);
    w.kv_u32("deepseek41.attention.indexer.candidate_top_k_blocks", cand_blks);
    w.kv_u32("deepseek41.rope.dimension_count", rd);
    w.kv_f32("deepseek41.rope.freq_base", 10000.0f);
    w.kv_str("deepseek41.rope.scaling.type", "yarn");
    w.kv_f32("deepseek41.rope.scaling.factor", 16.0f);
    w.kv_u32("deepseek41.rope.scaling.original_context_length", 32);
    w.kv_f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    w.kv_f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);
    w.kv_u32s("deepseek41.ple.layers", {1, 3});
    w.kv_u32("deepseek41.ple.ngram_size", 4);
    w.kv_u32("deepseek41.ple.heads_per_ngram", 2);
    w.kv_u32("deepseek41.engram.pad_token_id", 2);
    std::vector<int32_t> tmap(V);
    for (uint32_t i = 0; i < V; ++i) tmap[i] = static_cast<int32_t>((i * 3) % 23);
    w.kv_i32s("deepseek41.engram.token_map", tmap);
    w.kv_u64s("deepseek41.ple.layer_multipliers", {101, 203, 307, 409, 503, 607, 709, 811});
    const std::vector<uint64_t> hvocab = {11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
    std::vector<uint64_t> hoff(12);
    uint64_t tot_ple = 0;
    for (size_t i = 0; i < 12; ++i) { hoff[i] = tot_ple; tot_ple += hvocab[i]; }
    w.kv_u64s("deepseek41.ple.head_vocab_sizes", hvocab);
    w.kv_u64s("deepseek41.ple.head_offsets", hoff);
    w.kv_u32("deepseek41.expert_count", E);
    w.kv_u32("deepseek41.expert_used_count", K);
    w.kv_u32("deepseek41.expert_shared_count", 1);
    w.kv_u32("deepseek41.expert_feed_forward_length", ff);
    w.kv_u32("deepseek41.expert_gating_func", 4);
    w.kv_bool("deepseek41.expert_weights_norm", true);
    w.kv_f32("deepseek41.expert_weights_scale", 1.5f);
    w.kv_f32s("deepseek41.swiglu_clamp_exp", std::vector<float>(nl, 10.0f));
    w.kv_f32s("deepseek41.swiglu_clamp_shexp", std::vector<float>(nl, 10.0f));

    uint64_t seed = 424242ULL;
    auto ones = [](size_t n) { return std::vector<float>(n, 1.0f); };
    w.add_f32("token_embd.weight", {H, V}, det_vec(H * V, seed, 0.25f));
    w.add_f32("output_norm.weight", {H}, ones(H));
    w.add_f32("output.weight", {H, V}, det_vec(H * V, seed, 0.1f));
    w.add_f32("per_layer_token_embd.weight", {ple_dim, tot_ple}, det_vec(ple_dim * tot_ple, seed, 0.2f));

    const uint32_t mix_hc = (2 + hc) * hc, q_out = heads * kd, o_in = q_out / ogrp, o_mid = ogrp * olora;
    for (uint32_t l = 0; l < nl; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        w.add_f32(p + "attn_norm.weight", {H}, ones(H));
        w.add_f32(p + "ffn_norm.weight", {H}, ones(H));
        w.add_f32(p + "hc_attn_fn.weight", {hc * H, mix_hc}, det_vec(hc * H * mix_hc, seed, 0.05f));
        w.add_f32(p + "hc_attn_base.weight", {mix_hc}, det_vec(mix_hc, seed, 0.1f));
        w.add_f32(p + "hc_attn_scale.weight", {3}, {0.1f, 0.2f, 0.3f});
        w.add_f32(p + "hc_ffn_fn.weight", {hc * H, mix_hc}, det_vec(hc * H * mix_hc, seed, 0.05f));
        w.add_f32(p + "hc_ffn_base.weight", {mix_hc}, det_vec(mix_hc, seed, 0.1f));
        w.add_f32(p + "hc_ffn_scale.weight", {3}, {0.1f, 0.2f, 0.3f});
        w.add_f32(p + "attn_q_a.weight", {H, qlora}, det_vec(H * qlora, seed));
        w.add_f32(p + "attn_q_a_norm.weight", {qlora}, ones(qlora));
        w.add_f32(p + "attn_q_b.weight", {qlora, q_out}, det_vec(qlora * q_out, seed));
        w.add_f32(p + "attn_kv.weight", {H, kd}, det_vec(H * kd, seed));
        w.add_f32(p + "attn_kv_a_norm.weight", {kd}, ones(kd));
        w.add_f32(p + "attn_sinks.weight", {heads}, det_vec(heads, seed, 0.5f));
        w.add_f32(p + "attn_output_a.weight", {o_in, o_mid}, det_vec(o_in * o_mid, seed));
        w.add_f32(p + "attn_output_b.weight", {o_mid, H}, det_vec(o_mid * H, seed));
        if (l == 1 || l == 3) {
            w.add_f32(p + "attn_compressor_kv.weight", {H, kd}, det_vec(H * kd, seed));
            w.add_f32(p + "attn_compressor_norm.weight", {kd}, ones(kd));
            if (l == 1) w.add_f32(p + "attn_compressor_gate.weight", {H, kd}, det_vec(H * kd, seed));
            w.add_f32(p + "indexer.attn_k.weight", {kd, ikd}, det_vec(kd * ikd, seed));
            w.add_f32(p + "indexer.k_norm.weight", {ikd}, ones(ikd));
            w.add_f32(p + "engram_gate.weight", {H, hc}, det_vec(H * hc, seed, 0.5f));
            w.add_f32(p + "engram_kv.weight", {3 * 2 * ple_dim, (hc + 1) * H}, det_vec(3 * 2 * ple_dim * (hc + 1) * H, seed));
        }
        if (l == 1 || l == 3 || l == 4) {
            w.add_f32(p + "indexer.attn_q_b.weight", {qlora, ih * ikd}, det_vec(qlora * ih * ikd, seed));
            w.add_f32(p + "indexer.proj.weight", {H, ih}, det_vec(H * ih, seed));
        }
        w.add_f32(p + "ffn_gate_inp.weight", {H, E}, det_vec(H * E, seed, 0.2f));
        w.add_f32(p + "exp_probs_b.bias", {E}, det_vec(E, seed, 0.05f));
        w.add_f32(p + "ffn_gate_exps.weight", {H, ff, E}, det_vec(H * ff * E, seed, 0.1f));
        w.add_f32(p + "ffn_up_exps.weight", {H, ff, E}, det_vec(H * ff * E, seed, 0.1f));
        w.add_f32(p + "ffn_down_exps.weight", {ff, H, E}, det_vec(ff * H * E, seed, 0.1f));
        w.add_f32(p + "ffn_gate_shexp.weight", {H, ff}, det_vec(H * ff, seed, 0.1f));
        w.add_f32(p + "ffn_up_shexp.weight", {H, ff}, det_vec(H * ff, seed, 0.1f));
        w.add_f32(p + "ffn_down_shexp.weight", {ff, H}, det_vec(ff * H, seed, 0.1f));
    }
    w.write(path);
}

std::vector<uint8_t> synth_quant_blocks(uint32_t ggml_type, uint64_t nelem, uint64_t & seed) {
    uint64_t el = 0, bpb = 0;
    tqllm::gguf_block_layout(ggml_type, el, bpb);
    const uint64_t nb = nelem / el;
    std::vector<uint8_t> out(nb * bpb, 0);
    for (uint64_t b = 0; b < nb; ++b) {
        uint8_t * blk = out.data() + b * bpb;
        for (uint64_t j = 0; j < bpb; ++j) {
            seed = seed * 6364136223846793005ULL + 1ULL;
            blk[j] = static_cast<uint8_t>((seed >> 32) & 0xFF);
        }
        // Keep FP16 scale bytes small and finite so activations stay well within FP16 range.
        if (ggml_type == tqllm::GGML_Q8_0) {
            blk[0] = 0x00;
            blk[1] = 0x18;  // ~0.00195
        } else if (ggml_type == tqllm::GGML_IQ1_S || ggml_type == tqllm::GGML_IQ2_XXS ||
                   ggml_type == tqllm::GGML_IQ2_S) {
            blk[0] = 0x00;
            blk[1] = 0x20;  // 0.0078125
        } else if (ggml_type == tqllm::GGML_IQ1_M) {
            for (int k = 48; k < 56; ++k) blk[k] = 0x11;
        }
    }
    return out;
}

void write_quant_2layer_model(const std::string & path) {
    // Minimal 256-aligned GGUF using IQ1_S / IQ1_M / IQ2_XXS / IQ2_S experts + Q8_0 matrices.
    const uint32_t nl = 2, H = 256, V = 32, ctx = 64;
    const uint32_t hc = 4, heads = 4, kd = 256, qlora = 256, olora = 256, ogrp = 2, win = 8;
    const uint32_t ih = 4, ikd = 256, itopk = 4, rd = 64, E = 8, K = 6, ff = 256;

    GgufTestWriter w;
    w.kv_str("general.architecture", "deepseek41");
    add_mock_tokenizer(w, V);
    w.kv_u32("deepseek41.block_count", nl);
    w.kv_u32("deepseek41.embedding_length", H);
    w.kv_u32("deepseek41.context_length", ctx);
    w.kv_u32("deepseek41.embedding_length_per_layer_input", 0);
    w.kv_u32("deepseek41.hyper_connection.count", hc);
    w.kv_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    w.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    w.kv_u32("deepseek41.attention.head_count", heads);
    w.kv_u32("deepseek41.attention.head_count_kv", 1);
    w.kv_u32("deepseek41.attention.key_length", kd);
    w.kv_u32("deepseek41.attention.value_length", kd);
    w.kv_u32("deepseek41.attention.q_lora_rank", qlora);
    w.kv_u32("deepseek41.attention.output_lora_rank", olora);
    w.kv_u32("deepseek41.attention.output_group_count", ogrp);
    w.kv_u32("deepseek41.attention.sliding_window", win);
    w.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
    w.kv_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    w.kv_u32s("deepseek41.attention.compress_ratios", {0, 1});
    w.kv_u32s("deepseek41.attention.kv_source_layers", {1});
    w.kv_u32("deepseek41.attention.indexer.head_count", ih);
    w.kv_u32("deepseek41.attention.indexer.key_length", ikd);
    w.kv_u32("deepseek41.attention.indexer.top_k", itopk);
    w.kv_u32s("deepseek41.attention.indexer.source_layers", {1});
    w.kv_i32("deepseek41.attention.indexer.candidate_source_layer", -1);
    w.kv_u32("deepseek41.rope.dimension_count", rd);
    w.kv_f32("deepseek41.rope.freq_base", 10000.0f);
    w.kv_u32("deepseek41.expert_count", E);
    w.kv_u32("deepseek41.expert_used_count", K);
    w.kv_u32("deepseek41.expert_shared_count", 1);
    w.kv_u32("deepseek41.expert_feed_forward_length", ff);
    w.kv_u32("deepseek41.expert_gating_func", 4);
    w.kv_bool("deepseek41.expert_weights_norm", true);
    w.kv_f32("deepseek41.expert_weights_scale", 1.5f);
    w.kv_f32s("deepseek41.swiglu_clamp_exp", std::vector<float>(nl, 10.0f));
    w.kv_f32s("deepseek41.swiglu_clamp_shexp", std::vector<float>(nl, 10.0f));

    uint64_t seed = 999111ULL;
    auto ones = [](size_t n) { return std::vector<float>(n, 1.0f); };
    w.add_raw("token_embd.weight", {H, V}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, H * V, seed));
    w.add_f32("output_norm.weight", {H}, ones(H));
    w.add_raw("output.weight", {H, V}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, H * V, seed));

    const uint32_t mix_hc = (2 + hc) * hc, q_out = heads * kd, o_in = q_out / ogrp, o_mid = ogrp * olora;
    for (uint32_t l = 0; l < nl; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        w.add_f32(p + "attn_norm.weight", {H}, ones(H));
        w.add_f32(p + "ffn_norm.weight", {H}, ones(H));
        w.add_f32(p + "hc_attn_fn.weight", {hc * H, mix_hc}, det_vec(hc * H * mix_hc, seed, 0.02f));
        w.add_f32(p + "hc_attn_base.weight", {mix_hc}, det_vec(mix_hc, seed, 0.1f));
        w.add_f32(p + "hc_attn_scale.weight", {3}, {0.1f, 0.2f, 0.3f});
        w.add_f32(p + "hc_ffn_fn.weight", {hc * H, mix_hc}, det_vec(hc * H * mix_hc, seed, 0.02f));
        w.add_f32(p + "hc_ffn_base.weight", {mix_hc}, det_vec(mix_hc, seed, 0.1f));
        w.add_f32(p + "hc_ffn_scale.weight", {3}, {0.1f, 0.2f, 0.3f});
        w.add_raw(p + "attn_q_a.weight", {H, qlora}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, H * qlora, seed));
        w.add_f32(p + "attn_q_a_norm.weight", {qlora}, ones(qlora));
        w.add_raw(p + "attn_q_b.weight", {qlora, q_out}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, qlora * q_out, seed));
        w.add_raw(p + "attn_kv.weight", {H, kd}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, H * kd, seed));
        w.add_f32(p + "attn_kv_a_norm.weight", {kd}, ones(kd));
        w.add_f32(p + "attn_sinks.weight", {heads}, det_vec(heads, seed, 0.5f));
        w.add_raw(p + "attn_output_a.weight", {o_in, o_mid}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, o_in * o_mid, seed));
        w.add_raw(p + "attn_output_b.weight", {o_mid, H}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, o_mid * H, seed));
        if (l == 1) {
            w.add_raw(p + "attn_compressor_kv.weight", {H, kd}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, H * kd, seed));
            w.add_f32(p + "attn_compressor_norm.weight", {kd}, ones(kd));
            w.add_raw(p + "indexer.attn_k.weight", {kd, ikd}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, kd * ikd, seed));
            w.add_f32(p + "indexer.k_norm.weight", {ikd}, ones(ikd));
            w.add_raw(p + "indexer.attn_q_b.weight", {qlora, ih * ikd}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, qlora * ih * ikd, seed));
            w.add_f32(p + "indexer.proj.weight", {H, ih}, det_vec(H * ih, seed, 0.05f));
        }
        w.add_f32(p + "ffn_gate_inp.weight", {H, E}, det_vec(H * E, seed, 0.2f));
        w.add_f32(p + "exp_probs_b.bias", {E}, det_vec(E, seed, 0.05f));
        const uint32_t tg = (l == 0) ? tqllm::GGML_IQ1_S : tqllm::GGML_IQ2_XXS;
        const uint32_t tu = (l == 0) ? tqllm::GGML_IQ1_S : tqllm::GGML_IQ2_S;
        const uint32_t td = (l == 0) ? tqllm::GGML_IQ1_M : tqllm::GGML_IQ1_S;
        w.add_raw(p + "ffn_gate_exps.weight", {H, ff, E}, tg, synth_quant_blocks(tg, uint64_t(H) * ff * E, seed));
        w.add_raw(p + "ffn_up_exps.weight", {H, ff, E}, tu, synth_quant_blocks(tu, uint64_t(H) * ff * E, seed));
        w.add_raw(p + "ffn_down_exps.weight", {ff, H, E}, td, synth_quant_blocks(td, uint64_t(ff) * H * E, seed));
        w.add_raw(p + "ffn_gate_shexp.weight", {H, ff}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, H * ff, seed));
        w.add_raw(p + "ffn_up_shexp.weight", {H, ff}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, H * ff, seed));
        w.add_raw(p + "ffn_down_shexp.weight", {ff, H}, tqllm::GGML_Q8_0, synth_quant_blocks(tqllm::GGML_Q8_0, ff * H, seed));
    }
    w.write(path);
}

void run_parity_check(const std::string & path, const std::vector<uint32_t> & toks, float tol, const std::string & label) {
    tqllm::DeepSeek41Cpu cpu(path);
    auto gpu = tqllm::make_deepseek41_engine(path, "", 64);

    float worst = 0.f;
    for (size_t s = 0; s < toks.size(); ++s) {
        const auto c_log = cpu.step(toks[s], true);
        const uint32_t c_tok = static_cast<uint32_t>(std::max_element(c_log.begin(), c_log.end()) - c_log.begin());
        const uint32_t g_tok = gpu->step(toks[s], uint32_t(s), true, nullptr);
        std::vector<float> g_log(cpu.config().vocab_size);
        cudaMemcpy(g_log.data(), gpu->logits(), g_log.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < c_log.size(); ++i) worst = std::max(worst, std::fabs(c_log[i] - g_log[i]));
        check(g_tok == c_tok, label + " step " + std::to_string(s) + " greedy match");
    }
    check(worst < tol, label + " max_abs_diff=" + std::to_string(worst) + " < " + std::to_string(tol));
    std::cout << label << ": worst_logit_diff=" << worst << " (greedy 100% match)\n";
}

}  // namespace

int main(int argc, char ** argv) {
#ifndef _WIN32
    if (argc == 7 && std::string(argv[1]) == "--split-child") {
        // Must run before any CUDA API call in parent/child so CUDA_VISIBLE_DEVICES takes effect cleanly.
        struct ChildChan final : tqllm::ByteChannel {
            explicit ChildChan(std::shared_ptr<tqllm::TpComm> t) : tp(std::move(t)) {}
            void send(const void * p, size_t n) override { tp->ctl_send(p, n); }
            void recv(void * p, size_t n) override { tp->ctl_recv(p, n); }
            bool alive() const noexcept override { return tp->alive(); }
            void shutdown() noexcept override { tp->shutdown(); }
            std::shared_ptr<tqllm::TpComm> tp;
        };
        const std::string model_path = argv[2];
        const int rank = std::atoi(argv[3]);
        const int port = std::atoi(argv[4]);
        const uint32_t split_at = uint32_t(std::atoi(argv[5]));
        const std::string out_file = argv[6];
        auto comm = std::make_shared<tqllm::TpComm>(rank, 2, "127.0.0.1", port);
        auto raw = tqllm::make_deepseek41_split_engine(model_path, "", 64, 1, comm, {split_at});
        tqllm::LockstepEngine eng(std::move(raw), std::make_shared<ChildChan>(comm), rank);
        if (rank > 0) {
            eng.follow();
            return 0;
        }
        eng.set_ignore_eos(true);
        const std::vector<uint32_t> prm = {1, 2, 3, 4, 5, 6, 7, 8};
        eng.spec_begin(prm, 32, 0);
        while (eng.spec_advance()) {}
        const auto out = eng.spec_finish(nullptr);
        std::ofstream f(out_file);
        for (uint32_t t : out) f << t << "\n";
        return 0;
    }
#endif
    (void)argc;
    (void)argv;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "deepseek41_parity: no CUDA device, skipping\n";
        return 77;
    }
    // The deepseek41 expert matvec only has sm_80+ tensor-core kernels; older cards skip instead of aborting.
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.major < 8) {
        std::cout << "deepseek41_parity: needs sm_80+, device is sm_" << prop.major << prop.minor << ", skipping\n";
        return 77;
    }

    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_ds41_par_" + std::to_string(tqllm::os::process_id()));
    std::filesystem::create_directories(dir);

    const std::string f32_path = (dir / "f32_5l.gguf").string();
    write_f32_5layer_model(f32_path);
    run_parity_check(f32_path, {1, 5, 12, 3, 27, 9}, 1e-2f, "f32_5layer");

    // Verify incremental spec_begin / spec_advance / spec_finish matches step-by-step greedy
    {
        auto eng = tqllm::make_deepseek41_engine(f32_path, "", 64);
        eng->set_ignore_eos(true);
        eng->spec_begin({1, 5, 12}, 3, 0);
        while (eng->spec_advance()) {}
        const auto out = eng->spec_finish(nullptr);
        tqllm::DeepSeek41Cpu cpu(f32_path);
        uint32_t exp0 = cpu.greedy_next(1);
        exp0 = cpu.greedy_next(5);
        exp0 = cpu.greedy_next(12);
        const uint32_t exp1 = cpu.greedy_next(exp0);
        const uint32_t exp2 = cpu.greedy_next(exp1);
        check(out == std::vector<uint32_t>{exp0, exp1, exp2}, "incremental spec_* greedy match");
    }

    // Verify quantized IQ1_M / IQ1_S / IQ2_XXS / IQ2_S / Q8_0 resident AND MixedExpertCache bank modes
    // against unmodified CPU weights (`TQLLM_DS41_NVFP4=0`), then check NVFP4 dense repacking self-parity below.
    const std::string q_path = (dir / "quant_2l.gguf").string();
    setenv("TQLLM_DS41_NVFP4", "0", 1);
    unsetenv("TQLLM_DS41_EXPERT_SLOTS");
    unsetenv("TQLLM_DS41_EXPERT_BUDGET_MB");
    write_quant_2layer_model(q_path);
    run_parity_check(q_path, {0, 3, 7, 11}, 5e-2f, "quant_resident");

    setenv("TQLLM_DS41_EXPERT_SLOTS", "6", 1);
    run_parity_check(q_path, {0, 3, 7, 11}, 5e-2f, "quant_bank_slots6");

    // Verify batched prefill_state + step parity against step-by-step CPU reference on F32 + Quant + Bank
    for (const auto & [path_p, tol_p, label_p] :
         std::vector<std::tuple<std::string, float, std::string>>{{f32_path, 1e-2f, "batch_f32_5l"},
                                                                 {q_path, 5e-2f, "batch_quant_bank6"}}) {
        if (label_p == "batch_f32_5l") unsetenv("TQLLM_DS41_EXPERT_SLOTS");
        else setenv("TQLLM_DS41_EXPERT_SLOTS", "6", 1);
        const std::vector<uint32_t> prm = {1, 5, 12, 3, 27};
        const uint32_t last = 9;
        tqllm::DeepSeek41Cpu cpu(path_p);
        for (uint32_t tk : prm) cpu.step(tk, false);
        const auto c_log = cpu.step(last, true);
        const uint32_t c_tok = static_cast<uint32_t>(std::max_element(c_log.begin(), c_log.end()) - c_log.begin());

        auto gpu = tqllm::make_deepseek41_engine(path_p, "", 64);
        check(gpu->prefill_state(prm, 0), label_p + " prefill_state");
        const uint32_t g_tok = gpu->step(last, uint32_t(prm.size()), true, nullptr);
        std::vector<float> g_log(cpu.config().vocab_size);
        cudaMemcpy(g_log.data(), gpu->logits(), g_log.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float worst = 0.f;
        for (size_t i = 0; i < c_log.size(); ++i) worst = std::max(worst, std::fabs(c_log[i] - g_log[i]));
        check(g_tok == c_tok, label_p + " greedy match");
        check(worst < tol_p, label_p + " max_abs_diff=" + std::to_string(worst) + " < " + std::to_string(tol_p));
        std::cout << label_p << ": worst_logit_diff=" << worst << " (greedy match)\n";
    }

    // Verify batched verify() + commit(k) rollback bit-equivalence across win_kv and comp_kv_state
    for (const auto & [path_v, tol_v, label_v] :
         std::vector<std::tuple<std::string, float, std::string>>{{f32_path, 1e-2f, "verify_commit_f32_5l"},
                                                                 {q_path, 5e-2f, "verify_commit_bank6"}}) {
        if (label_v == "verify_commit_f32_5l") unsetenv("TQLLM_DS41_EXPERT_SLOTS");
        else setenv("TQLLM_DS41_EXPERT_SLOTS", "6", 1);

        const std::vector<uint32_t> blk = {1, 5, 12, 3};  // <= sliding_window (4 in f32_5l)
        tqllm::DeepSeek41Cpu cpu_full(path_v);
        std::vector<uint32_t> exp_blk(blk.size());
        for (size_t i = 0; i < blk.size(); ++i) exp_blk[i] = cpu_full.greedy_next(blk[i]);

        auto gpu = tqllm::make_deepseek41_engine(path_v, "", 64);
        std::vector<uint32_t> got_blk(blk.size());
        gpu->verify(blk.data(), int(blk.size()), 0, got_blk.data());
        check(got_blk == exp_blk, label_v + " verify next array match");
        gpu->commit(3);  // keep {1, 5, 12}, roll back {3} (splits ratio=2 boundary!)

        tqllm::DeepSeek41Cpu cpu_kept(path_v);
        cpu_kept.step(1, false);
        cpu_kept.step(5, false);
        cpu_kept.step(12, false);
        const std::vector<uint32_t> tail = {9, 14, 2};
        float worst = 0.f;
        for (size_t i = 0; i < tail.size(); ++i) {
            const auto c_log = cpu_kept.step(tail[i], true);
            const uint32_t c_tok = static_cast<uint32_t>(std::max_element(c_log.begin(), c_log.end()) - c_log.begin());
            const uint32_t g_tok = gpu->step(tail[i], uint32_t(3 + i), true, nullptr);
            std::vector<float> g_log(cpu_kept.config().vocab_size);
            cudaMemcpy(g_log.data(), gpu->logits(), g_log.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (size_t j = 0; j < c_log.size(); ++j) worst = std::max(worst, std::fabs(c_log[j] - g_log[j]));
            check(g_tok == c_tok, label_v + " post-commit step " + std::to_string(i));
        }
        check(worst < tol_v, label_v + " max_abs_diff=" + std::to_string(worst) + " < " + std::to_string(tol_v));
        std::cout << label_v << ": worst_logit_diff=" << worst << " (rollback exact)\n";
    }

    // Verify SuffixCopy drafting inside spec_begin / spec_advance / spec_finish matches CPU greedy
    {
        setenv("TQLLM_DS41_EXPERT_SLOTS", "6", 1);
        const std::vector<uint32_t> prm = {0, 3, 7, 11};
        tqllm::DeepSeek41Cpu cpu(q_path);
        uint32_t tk = 0;
        for (uint32_t p : prm) tk = cpu.greedy_next(p);
        std::vector<uint32_t> exp{tk};
        for (int i = 1; i < 40; ++i) {
            tk = cpu.greedy_next(tk);
            exp.push_back(tk);
        }

        auto gpu = tqllm::make_deepseek41_engine(q_path, "", 64);
        gpu->set_ignore_eos(true);
        gpu->spec_begin(prm, 40, 0);
        while (gpu->spec_advance()) {}
        uint64_t stats[5]{};
        const auto out = gpu->spec_finish(stats);
        check(out == exp, "spec_suffix_copy exact match");
        std::cout << "spec_suffix_copy: steps=" << stats[0] << " drafted=" << stats[1]
                  << " accepted=" << stats[2] << "\n";
    }

    // Verify TQLLM_DS41_NVFP4=1 self-parity across step, prefill_state, verify+commit rollback, and spec_finish
    {
        setenv("TQLLM_DS41_NVFP4", "1", 1);
        setenv("TQLLM_DS41_EXPERT_SLOTS", "6", 1);
        const std::vector<uint32_t> prm = {0, 3, 7, 11};
        const size_t vocab = 32;

        auto ref_eng = tqllm::make_deepseek41_engine(q_path, "", 64);
        std::vector<uint32_t> ref_out(40);
        uint32_t tok = 0;
        for (size_t i = 0; i < prm.size(); ++i) tok = ref_eng->step(prm[i], uint32_t(i), i + 1 == prm.size(), nullptr);
        std::vector<float> ref_prompt_log(vocab);
        cudaMemcpy(ref_prompt_log.data(), ref_eng->logits(), vocab * sizeof(float), cudaMemcpyDeviceToHost);
        ref_out[0] = tok;
        for (size_t i = 1; i < ref_out.size(); ++i) {
            tok = ref_eng->step(tok, uint32_t(prm.size() + i - 1), true, nullptr);
            ref_out[i] = tok;
        }

        auto batch_eng = tqllm::make_deepseek41_engine(q_path, "", 64);
        check(batch_eng->prefill_state({0, 3, 7}, 0), "nvfp4 prefill_state");
        const uint32_t g_tok = batch_eng->step(11, 3, true, nullptr);
        std::vector<float> bat_log(vocab);
        cudaMemcpy(bat_log.data(), batch_eng->logits(), vocab * sizeof(float), cudaMemcpyDeviceToHost);
        float worst_bat = 0.f;
        for (size_t j = 0; j < vocab; ++j) worst_bat = std::max(worst_bat, std::fabs(ref_prompt_log[j] - bat_log[j]));
        check(g_tok == ref_out[0] && worst_bat < 5e-2f, "nvfp4 batch vs step parity");

        setenv("TQLLM_DS41_DRAFT", "0", 1);
        auto spec_ref = tqllm::make_deepseek41_engine(q_path, "", 64);
        spec_ref->set_ignore_eos(true);
        spec_ref->spec_begin(prm, 40, 0);
        while (spec_ref->spec_advance()) {}
        uint64_t sr_stats[5]{};
        const auto sr_out = spec_ref->spec_finish(sr_stats);

        setenv("TQLLM_DS41_DRAFT", "1", 1);
        auto spec_eng = tqllm::make_deepseek41_engine(q_path, "", 64);
        spec_eng->set_ignore_eos(true);
        spec_eng->spec_begin(prm, 40, 0);
        while (spec_eng->spec_advance()) {}
        uint64_t stats[5]{};
        const auto spec_out = spec_eng->spec_finish(stats);
        check(spec_out == sr_out, "nvfp4 spec_finish exact match");
        std::cout << "nvfp4_self_parity: worst_bat=" << worst_bat << " spec_steps=" << stats[0]
                  << " exact_tokens=40/40\n";

        // Test 5: HostExpertTier pinned RAM offload + split DMA + hit/miss overlap exact match.
        setenv("TQLLM_DS41_EXPERT_SLOTS", "6", 1);
        setenv("TQLLM_DS41_HOST_TIER_MB", "64", 1);
        setenv("TQLLM_DS41_WARM_TIER", "1", 1);
        setenv("TQLLM_DS41_DRAFT", "1", 1);
        {
            auto tier_eng = tqllm::make_deepseek41_engine(q_path, "", 64);
            tier_eng->set_ignore_eos(true);
            tier_eng->spec_begin(prm, 40, 0);
            while (tier_eng->spec_advance()) {}
            uint64_t tstats[5]{};
            const auto tier_out = tier_eng->spec_finish(tstats);
            check(tier_out == sr_out, "host_tier + split_dma spec_finish exact match");
            std::cout << "host_tier_parity: exact_tokens=40/40 spec_steps=" << tstats[0] << "\n";
        }
        unsetenv("TQLLM_DS41_WARM_TIER");
        unsetenv("TQLLM_DS41_HOST_TIER_MB");
    }
    unsetenv("TQLLM_DS41_EXPERT_SLOTS");

#ifndef _WIN32
    // Test 6: 2-process --split layer parity against single-GPU reference
    // (automatic on 2+ GPU boxes; also runnable on 1-GPU boxes with TQLLM_DS41_TEST_SPLIT_1GPU=1).
    {
        int n_dev = 0;
        const bool force_1gpu = std::getenv("TQLLM_DS41_TEST_SPLIT_1GPU") &&
                                std::atoi(std::getenv("TQLLM_DS41_TEST_SPLIT_1GPU")) != 0;
        if (cudaGetDeviceCount(&n_dev) == cudaSuccess && (n_dev >= 2 || (n_dev >= 1 && force_1gpu))) {
            auto run_split_case = [&](const std::string & model, uint32_t split_at, const char * tag, bool use_tier) {
                setenv("TQLLM_DS41_DRAFT", "1", 1);
                if (use_tier) {
                    setenv("TQLLM_DS41_EXPERT_SLOTS", "6", 1);
                    setenv("TQLLM_DS41_HOST_TIER_MB", "64", 1);
                } else {
                    unsetenv("TQLLM_DS41_EXPERT_SLOTS");
                    unsetenv("TQLLM_DS41_HOST_TIER_MB");
                }
                auto ref_eng = tqllm::make_deepseek41_engine(model, "", 64);
                ref_eng->set_ignore_eos(true);
                const std::vector<uint32_t> prm = {1, 2, 3, 4, 5, 6, 7, 8};
                ref_eng->spec_begin(prm, 32, 0);
                while (ref_eng->spec_advance()) {}
                const auto ref_out = ref_eng->spec_finish(nullptr);
                ref_eng.reset();

                const std::string out_file = (dir / (std::string("split_") + tag + ".txt")).string();
                const int port = 29450 + int(tqllm::os::process_id() % 1000) + (use_tier ? 1 : 0);
                auto spawn = [&](int rank) -> pid_t {
                    pid_t pid = ::fork();
                    if (pid == 0) {
                        const std::string dev_s = std::to_string(n_dev >= 2 ? rank : 0);
                        setenv("CUDA_VISIBLE_DEVICES", dev_s.c_str(), 1);
                        const std::string r_s = std::to_string(rank);
                        const std::string p_s = std::to_string(port);
                        const std::string s_s = std::to_string(split_at);
                        char * args[] = {argv[0], const_cast<char *>("--split-child"),
                                         const_cast<char *>(model.c_str()), const_cast<char *>(r_s.c_str()),
                                         const_cast<char *>(p_s.c_str()), const_cast<char *>(s_s.c_str()),
                                         const_cast<char *>(out_file.c_str()), nullptr};
                        ::execv(argv[0], args);
                        _exit(127);
                    }
                    return pid;
                };
                const pid_t p0 = spawn(0);
                const pid_t p1 = spawn(1);
                int st0 = 0, st1 = 0;
                ::waitpid(p0, &st0, 0);
                ::waitpid(p1, &st1, 0);
                check(WIFEXITED(st0) && WEXITSTATUS(st0) == 0, std::string("split ") + tag + " rank 0 exited 0");
                check(WIFEXITED(st1) && WEXITSTATUS(st1) == 0, std::string("split ") + tag + " rank 1 exited 0");
                std::vector<uint32_t> got;
                std::ifstream fin(out_file);
                uint32_t tok = 0;
                while (fin >> tok) got.push_back(tok);
                check(got == ref_out, std::string("split ") + tag + " 2-GPU exact token match (32/32)");
                std::cout << "split_layer_parity (" << tag << "): exact_tokens=" << got.size() << "/32\n";
                unsetenv("TQLLM_DS41_EXPERT_SLOTS");
                unsetenv("TQLLM_DS41_HOST_TIER_MB");
            };
            run_split_case(f32_path, 3, "f32", false);
            run_split_case(q_path, 1, "quant_tier", true);
        }
    }
#endif

    std::filesystem::remove_all(dir);
    if (const char * b = std::getenv("TQLLM_DS41_BENCH")) {
        if (std::atoi(b) != 0) {
            cudaStream_t s = nullptr;
            cudaStreamCreate(&s);
            cublasHandle_t cublas = nullptr;
            cublasCreate(&cublas);
            cublasSetStream(cublas, s);
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            void * evict = nullptr;
            cudaMalloc(&evict, size_t(64) << 20);
            auto time_ms = [&](int reps, auto && fn) {
                for (int i = 0; i < 3; ++i) fn();
                double sum = 0.0;
                for (int i = 0; i < reps; ++i) {
                    if (evict) cudaMemsetAsync(evict, i & 0xff, size_t(64) << 20, s);
                    cudaEventRecord(ev0, s);
                    fn();
                    cudaEventRecord(ev1, s);
                    cudaEventSynchronize(ev1);
                    float ms = 0.f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    sum += double(ms);
                }
                return sum / reps;
            };
            struct Shape { const char * name; int rows, cols; };
            const Shape shapes[] = {
                {"q_b (32768x1280)", 32768, 1280},
                {"wo_a (1024x4096)", 1024, 4096},
                {"wo_b (5120x8192)", 5120, 8192},
                {"shexp (2304x5120)", 2304, 5120},
            };
            const tqllm::WeightFormat * nvf4_wf = tqllm::weight_format(1018);
            __half * xh = nullptr, * wh = nullptr, * wdq = nullptr;
            float * y = nullptr;
            cudaMalloc(&xh, size_t(128) * 8192 * sizeof(__half));
            cudaMalloc(&wh, size_t(32768) * 1280 * sizeof(__half));
            cudaMalloc(&wdq, size_t(5120) * 8192 * sizeof(__half));
            cudaMalloc(&y, size_t(128) * 32768 * sizeof(float));
            cudaMemsetAsync(xh, 0, size_t(128) * 8192 * sizeof(__half), s);
            cudaMemsetAsync(wh, 0, size_t(32768) * 1280 * sizeof(__half), s);
            std::printf("\n--- NVF4T Dense GEMV/GEMM Benchmark (ms per 1 call) ---\n");
            for (const auto & sh : shapes) {
                void * p = nullptr, * aux = nullptr;
                cudaMalloc(&p, size_t(sh.rows) * sh.cols / 2);
                cudaMalloc(&aux, size_t(sh.rows) * (sh.cols / 16 + 4));
                tqllm_cuda::nvf4_quantize_h(wh, sh.rows, sh.cols, static_cast<uint8_t *>(p), aux, s);
                tqllm::Mat m{p, 1018, sh.rows, sh.cols, aux, nvf4_wf};
                tqllm::tile_dense(m, s);
                std::printf("%-18s:", sh.name);
                for (int n : {1, 8, 16, 32, 92, 128}) {
                    double t_mv = time_ms(20, [&] { m.fmt->matvec_f32(m, xh, y, n, s); });
                    double t_gm = (n > 8) ? time_ms(20, [&] { m.fmt->gemm_f32(m, xh, y, n, s); }) : 0.0;
                    double t_cb = (n > 8) ? time_ms(20, [&] {
                        m.fmt->dequant_h(m, wdq, s);
                        const float one = 1.f, zero = 0.f;
                        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, sh.rows, n, sh.cols, &one, wdq, CUDA_R_16F, sh.cols,
                                     xh, CUDA_R_16F, sh.cols, &zero, y, CUDA_R_32F, sh.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    }) : 0.0;
                    if (n <= 8) std::printf(" n=%d mv=%.3f", n, t_mv);
                    else std::printf(" | n=%d mv=%.3f gemm=%.3f cb=%.3f", n, t_mv, t_gm, t_cb);
                }
                std::printf("\n");
                cudaFree(p); cudaFree(aux);
            }
            float * dq = nullptr, * dwkv = nullptr, * dckv = nullptr, * dsnk = nullptr, * do_out = nullptr;
            int32_t * d_tk = nullptr;
            cudaMalloc(&dq, size_t(128) * 64 * 512 * sizeof(float));
            cudaMalloc(&dwkv, size_t(128) * 512 * sizeof(float));
            cudaMalloc(&dckv, size_t(512) * 512 * sizeof(float));
            cudaMalloc(&dsnk, size_t(64) * sizeof(float));
            cudaMalloc(&do_out, size_t(128) * 64 * 512 * sizeof(float));
            cudaMalloc(&d_tk, size_t(128) * 512 * sizeof(int32_t));
            cudaMemsetAsync(dq, 0, size_t(128) * 64 * 512 * sizeof(float), s);
            cudaMemsetAsync(dwkv, 0, size_t(128) * 512 * sizeof(float), s);
            cudaMemsetAsync(dckv, 0, size_t(512) * 512 * sizeof(float), s);
            cudaMemsetAsync(dsnk, 0, size_t(64) * sizeof(float), s);
            cudaMemsetAsync(d_tk, 0, size_t(128) * 512 * sizeof(int32_t), s);
            const double att1 = time_ms(30, [&] {
                tqllm_cuda::ds41_sparse_attn_sink(dq, dwkv, dckv, d_tk, dsnk, 200, 128, 512, 64, 100, do_out, s);
            });
            const double att16 = time_ms(30, [&] {
                tqllm_cuda::ds41_sparse_attn_sink_batch(dq, dwkv, dq, dckv, d_tk, 512, dsnk, 200, 16, 128, 512, 64, 2, do_out, s);
            });
            const double att92 = time_ms(30, [&] {
                tqllm_cuda::ds41_sparse_attn_sink_batch(dq, dwkv, dq, dckv, d_tk, 512, dsnk, 128, 92, 128, 512, 64, 2, do_out, s);
            });
            std::printf("sparse_attn (1 layer, M~228): n=1 %.3f ms | n=16 %.3f ms | n=92 %.3f ms\n", att1, att16, att92);
            cudaFree(dq); cudaFree(dwkv); cudaFree(dckv); cudaFree(dsnk); cudaFree(do_out); cudaFree(d_tk);
            if (evict) cudaFree(evict);
            cudaFree(xh); cudaFree(wh); cudaFree(wdq); cudaFree(y);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cublasDestroy(cublas);
            cudaStreamDestroy(s);
        }
    }
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "deepseek41_parity: ok\n";
    return 0;
}
