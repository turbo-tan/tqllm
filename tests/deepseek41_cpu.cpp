// DeepSeek-V4.1-Flash-1214 CPU reference tests: math primitives + full 5-layer synthetic GGUF parity runner.
#include "deepseek41_arch.hpp"
#include "deepseek41_cpu.hpp"
#include "deepseek41_engram.hpp"
#include "platform/os_file.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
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

struct FullGgufWriter {
    std::string kv_buf;
    std::string tensor_buf;
    std::vector<std::vector<float>> payloads;
    uint64_t n_kv = 0;
    uint64_t n_tensors = 0;
    uint64_t next_off = 0;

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
    void add_f32(const std::string & name, const std::vector<uint64_t> & dims, std::vector<float> data) {
        put_str(tensor_buf, name);
        put<uint32_t>(tensor_buf, static_cast<uint32_t>(dims.size()));
        for (auto d : dims) put<uint64_t>(tensor_buf, d);
        put<uint32_t>(tensor_buf, 0);  // GGML_F32
        put<uint64_t>(tensor_buf, next_off);
        const uint64_t bytes = uint64_t(data.size()) * 4;
        const uint64_t padded = ((bytes + 31) / 32) * 32;
        next_off += padded;
        payloads.push_back(std::move(data));
        ++n_tensors;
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
            out.write(reinterpret_cast<const char *>(p.data()), static_cast<std::streamsize>(p.size() * 4));
            const size_t b = p.size() * 4;
            const size_t tpad = (32 - (b % 32)) % 32;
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

void write_synthetic_model(const std::string & path) {
    // 5 layers covering every branch of DeepSeek-V4.1:
    // l=0: win only (ratio 0)
    // l=1: ratio 2 + kv_source + index_source + Engram
    // l=2: ratio 2 + non-source (shares kv & idx from l=1)
    // l=3: ratio 1 + kv_source + candidate_source_layer + Engram
    // l=4: ratio 1 + index_source (uses candidates from l=3, shares kv from l=3)
    const uint32_t nl = 5, H = 64, V = 32, ctx = 128, ple_dim = 16;
    const uint32_t hc = 4, heads = 8, kd = 32, qlora = 32, olora = 16, ogrp = 4, win = 4;
    const uint32_t ih = 4, ikd = 32, itopk = 3, cand_bs = 2, cand_blks = 2, rd = 16;
    const uint32_t E = 6, K = 2, ff = 32;

    FullGgufWriter w;
    w.kv_str("general.architecture", "deepseek41");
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
    // 2 layers * 3 ngrams * 2 heads = 12 heads
    const std::vector<uint64_t> hvocab = {11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
    std::vector<uint64_t> hoff(12);
    uint64_t tot_ple = 0;
    for (size_t i = 0; i < 12; ++i) {
        hoff[i] = tot_ple;
        tot_ple += hvocab[i];
    }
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

    const uint32_t mix_hc = (2 + hc) * hc;
    const uint32_t q_out = heads * kd;
    const uint32_t o_in = q_out / ogrp;
    const uint32_t o_mid = ogrp * olora;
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
            if (l == 1) {
                w.add_f32(p + "attn_compressor_gate.weight", {H, kd}, det_vec(H * kd, seed));
            }
            w.add_f32(p + "indexer.attn_k.weight", {kd, ikd}, det_vec(kd * ikd, seed));
            w.add_f32(p + "indexer.k_norm.weight", {ikd}, ones(ikd));
            w.add_f32(p + "engram_gate.weight", {H, hc}, det_vec(H * hc, seed, 0.5f));
            w.add_f32(p + "engram_kv.weight", {3 * 2 * ple_dim, (hc + 1) * H},
                      det_vec(3 * 2 * ple_dim * (hc + 1) * H, seed));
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

void test_math_primitives() {
    // 1. Interleaved RoPE inverse roundtrip on tail slice only
    std::vector<float> cos_t, sin_t;
    tqllm::deepseek41_precompute_yarn_freqs(16, 8, 32, 160000.0f, 16.0f, 32.0f, 1.0f, cos_t, sin_t);
    std::vector<float> v(32);
    for (size_t i = 0; i < 32; ++i) v[i] = 0.1f * float(i) - 1.2f;
    const auto v0 = v;
    tqllm::deepseek41_apply_interleaved_rope(v.data(), 32, 16, &cos_t[5 * 8], &sin_t[5 * 8], false);
    for (size_t i = 0; i < 16; ++i) check(std::fabs(v[i] - v0[i]) == 0.0f, "head prefix untouched by partial RoPE");
    tqllm::deepseek41_apply_interleaved_rope(v.data(), 32, 16, &cos_t[5 * 8], &sin_t[5 * 8], true);
    for (size_t i = 0; i < 32; ++i) check(std::fabs(v[i] - v0[i]) < 1e-5f, "inverse RoPE roundtrip");

    // 2. Sinkhorn doubly stochastic property
    const std::vector<float> mixes(24, 0.1f), base(24, 0.0f);
    const float scale[3] = {1.0f, 1.0f, 1.0f};
    float pre[4], post[4], comb[16];
    tqllm::deepseek41_hc_sinkhorn(mixes.data(), scale, base.data(), 4, 20, 1e-6f, pre, post, comb);
    for (int r = 0; r < 4; ++r) {
        float rs = 0.0f, cs = 0.0f;
        for (int c = 0; c < 4; ++c) {
            rs += comb[r * 4 + c];
            cs += comb[c * 4 + r];
        }
        check(std::fabs(rs - 1.0f) < 1e-4f, "Sinkhorn row sum ~ 1");
        check(std::fabs(cs - 1.0f) < 1e-4f, "Sinkhorn col sum ~ 1");
    }

    // 3. sqrtsoftplus MoE router
    const float logits[4] = {-2.0f, 0.0f, 2.0f, 4.0f};
    const float bias[4] = {10.0f, 0.0f, 0.0f, 0.0f};
    int32_t ids[2] = {};
    float w[2] = {};
    tqllm::deepseek41_route_sqrtsoftplus(logits, bias, 4, 2, true, 1.5f, ids, w);
    check(ids[0] == 0 && ids[1] == 3, "bias picks expert 0 and 3");
    check(std::fabs((w[0] + w[1]) - 1.5f) < 1e-5f, "unbiased weights normalize to scale 1.5");
    check(w[1] > w[0], "unbiased weight for expert 3 > biased expert 0");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--write-and-dump") {
        // Diagnostic helper for Python ds41_ref parity verification.
        const std::string p = argv[2];
        write_synthetic_model(p);
        tqllm::DeepSeek41Cpu cpu(p);
        const std::vector<uint32_t> toks = {1, 5, 12, 3, 27, 9};
        for (size_t s = 0; s < toks.size(); ++s) {
            const auto logits = cpu.step(toks[s], true);
            std::cout << "STEP " << s;
            for (float v : logits) std::cout << " " << v;
            std::cout << "\n";
        }
        return 0;
    }

    test_math_primitives();

    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_ds41_cpu_" + std::to_string(tqllm::os::process_id()));
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "synth5.gguf").string();
    write_synthetic_model(path);

    {
        tqllm::DeepSeek41Cpu cpu(path);
        const std::vector<uint32_t> toks = {1, 5, 12, 3, 27, 9};
        std::vector<std::vector<float>> run1;
        for (uint32_t t : toks) {
            const auto logits = cpu.step(t, true);
            check(logits.size() == 32, "logits size == 32");
            for (float v : logits) check(std::isfinite(v), "finite logit");
            run1.push_back(logits);
        }
        cpu.reset();
        for (size_t i = 0; i < toks.size(); ++i) {
            const auto logits = cpu.step(toks[i], true);
            for (size_t v = 0; v < logits.size(); ++v) {
                check(std::fabs(logits[v] - run1[i][v]) < 1e-6f, "reset repeatability");
            }
        }
    }

    std::filesystem::remove_all(dir);
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "deepseek41_cpu: ok\n";
    return 0;
}
