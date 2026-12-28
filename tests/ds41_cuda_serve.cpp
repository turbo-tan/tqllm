// DeepSeek-V4.1 CUDA engine as the server drives it: chunked prefill, client sampling, idle drain, and layer-major
// prefill on lent expert banks with a cancel at every prefill check. Part of test-ds41-cuda-parity (fixture from
// ds41_ref.cpp).
#include "dequant.hpp"
#include "device_caps.hpp"
#include "ds41_config.hpp"
#include "ds41_cpu_ref.hpp"
#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"
#include "ds41_fp4_kv.cuh"
#include "engine.hpp"
#include "gguf.hpp"
#include "platform/os_file.hpp"
#include "prefill_observer.hpp"
#include "quant_kernels.cuh"
#include "tqllm/model.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

int ds41_cuda_serve_ext_tests(const std::string &iq_path);  // ds41_cuda_serve_ext.cpp
int ds41_cuda_fitq2_tests(const std::string &iq_path);      // ds41_cuda_fitq2.cpp
int ds41_check_verify_parity(const tqllm::GgufFile &gx, const tqllm::Ds41Config &cfg_x, uint32_t ctx,
                             const std::vector<uint32_t> &prompt, int mt, const char *label);

namespace {

int g_failures = 0;
void check(bool ok, const std::string & what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_failures;
    }
}

void test_chunked_prefill_and_sampling(const std::string &iq_path) {
    // Chunked prefill + client sampling + drain_idle tests on the IQ fixture.
    const auto giq = gguf_open(iq_path);
    const auto ciq = ds41_parse_config(giq);
    auto eng = make_ds41_engine(giq, ciq, 512, {0, uint32_t(ciq.n_layer)}, {}, 0, true, 0, nullptr, false);
    auto ref = make_ds41_engine(giq, ciq, 512, {0, uint32_t(ciq.n_layer)}, {}, 0, true, 0, nullptr, false);
    check(eng->chunked_prefill(), "single-GPU DS41 exposes v3 chunked prefill");
    ds41_set_prefill_window(*eng, 128);
    ds41_set_prefill_window(*ref, 128);
    std::vector<uint32_t> prompt(270);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 5 + 3) % ciq.vocab);
    eng->set_ignore_eos(true);
    ref->set_ignore_eos(true);
    eng->chunked_prefill()->spec_prefill_begin(prompt, 6, 0);
    int steps = 0;
    while (eng->chunked_prefill()->spec_prefill_step()) ++steps;
    check(steps == 2, "chunked prefill splits 270 tokens into 3 windows of 128 (2 intermediate steps)");
    while (eng->spec_advance()) {}
    const auto got_chunked = eng->spec_finish(nullptr);
    const auto want_mono = ref->generate_spec(prompt, 6, 0, nullptr);
    check(got_chunked == want_mono, "spec_prefill_begin/step matches spec_begin bit-for-bit");
    eng->drain_idle();

    // Mid-prefill abort cleanly resets session so next request succeeds.
    eng->chunked_prefill()->spec_prefill_begin(prompt, 4, 0);
    check(eng->chunked_prefill()->spec_prefill_step(), "first window leaves more chunks pending");
    eng->spec_abort(0);
    const auto after_abort = eng->generate_spec(prompt, 6, 0, nullptr);
    check(after_abort == want_mono, "request after mid-prefill spec_abort matches reference");

    // Sampling respects temperature/seed (reproducible) and penalties (repeat/presence/frequency).
    eng->set_sampling(1.2f, 0.95f, 8, 12345ull, 0.0f);
    eng->set_penalties(1.0f, 0.0f);
    const auto s1 = eng->generate_spec(prompt, 10, 0, nullptr);
    eng->set_sampling(1.2f, 0.95f, 8, 12345ull, 0.0f);
    const auto s2 = eng->generate_spec(prompt, 10, 0, nullptr);
    check(s1 == s2 && s1.size() == 10, "sampling is deterministic for identical seed");
    eng->set_sampling(1.2f, 0.95f, 8, 99999ull, 0.0f);
    const auto s3 = eng->generate_spec(prompt, 10, 0, nullptr);
    check(s3 != s1, "different sampling seeds change sampled tokens");
    // step() is the greedy API (Engine::step, Model::generate) even while a client's sampling is set.
    {
        const std::vector<uint32_t> head(prompt.begin(), prompt.begin() + 39);
        eng->prefill_state(head, 0);
        ref->prefill_state(head, 0);
        uint32_t a = prompt[39], b = prompt[39];
        bool same = true;
        for (uint32_t p = 39; p < 45; ++p) {
            a = eng->step(a, p, true, nullptr);
            b = ref->step(b, p, true, nullptr);
            same = same && a == b;
        }
        check(same, "step() stays greedy after set_sampling");
    }
    // Penalties are sampling options: at temperature 0 the output stays the plain greedy one.
    eng->set_sampling(0.0f, 1.0f, 0, 0ull, 100.0f);
    eng->set_penalties(1.5f, 1.0f);
    const auto sp = eng->generate_spec(prompt, 4, 0, nullptr);
    check(sp == std::vector<uint32_t>(want_mono.begin(), want_mono.begin() + 4),
          "temperature 0 ignores penalties (greedy output)");
}

// Layer-major prefill with every bank lent, as on a 24 GB card with a long prompt: a cold request computes the unbuilt
// layers on temporary banks, a warm one lends its built banks through the ledger and refills them afterwards. A cancel
// at any prefill check (between two lots of a temporary bank too) leaves an engine whose next request is unchanged.
void test_cuda_borrow_and_cancel(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const size_t one_slot = size_t(cfg.ff_exp) * (2 * 52 + 68);
    const size_t full = size_t(cfg.n_layer) * size_t(cfg.n_experts) * one_slot;
    auto ref = make_ds41_engine(g, cfg, 512, range, {}, full, true, 0, nullptr, false);
    auto eng = make_ds41_engine(g, cfg, 512, range, {}, full, true, 0, nullptr, false);
    for (Engine *e : {ref.get(), eng.get()}) {
        ds41_set_prefill_window(*e, 128);
        e->set_ignore_eos(true);
    }
    std::vector<uint32_t> prompt(200);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 11 + i / 3 + 7) % cfg.vocab);
    const auto want = ref->generate_spec(prompt, 4, 0, nullptr);
    std::vector<int> planned(cfg.n_layer);
    for (int l = 0; l < int(cfg.n_layer); ++l) planned[size_t(l)] = ds41_bank_capacity(*ref, l);
    check(planned[0] > int(cfg.n_experts_used), "full banks hold more experts than one temporary bank");
    auto banks_at_plan = [&] {
        for (int l = 0; l < int(cfg.n_layer); ++l) {
            const int cap = ds41_bank_capacity(*eng, l);
            if (cap && cap != planned[size_t(l)]) return false;
        }
        return true;
    };

    const int temp = int(cfg.n_experts_used);  // temporary banks smaller than the planned ones: several lots per layer
    ds41_force_prefill_borrow(*eng, true, temp);
    check(eng->generate_spec(prompt, 4, 0, nullptr) == want, "cold prefill on temporary banks keeps greedy tokens");
    check(eng->generate_spec(prompt, 4, 0, nullptr) == want, "warm banks lent through the ledger keep greedy tokens");

    // The first token is streamed before the lent banks are rebuilt (time to first token = the prefill's).
    {
        int calls = 0, banks_at_hook = -1;
        std::vector<uint32_t> first;
        eng->set_first_token_hook([&] {
            ++calls;
            first = eng->spec_tokens(0);
            banks_at_hook = 0;
            for (int l = 0; l < int(cfg.n_layer); ++l) banks_at_hook += ds41_bank_capacity(*eng, l) > 0;
        });
        eng->spec_begin(prompt, 4, 0);
        eng->set_first_token_hook(nullptr);
        int banks_after = 0;
        for (int l = 0; l < int(cfg.n_layer); ++l) banks_after += ds41_bank_capacity(*eng, l) > 0;
        while (eng->spec_advance()) {}
        check(calls == 1 && first.size() == 1 && first[0] == want[0], "first-token hook sees the first token once");
        check(banks_at_hook == 0 && banks_after > 0, "first-token hook runs before the lent banks are rebuilt");
        check(eng->spec_finish(nullptr) == want, "request with a first-token hook keeps greedy tokens");
    }

    // generate_spec is one lockstep call on every rank: a hook error surfaces only after the whole generation ran, and
    // the engine serves the next request unchanged.
    {
        int hook_calls = 0;
        eng->set_first_token_hook([&] { ++hook_calls; throw std::runtime_error("client gone"); });
        bool threw = false;
        try {
            (void)eng->generate_spec(prompt, 4, 0, nullptr);
        } catch (const std::runtime_error &e) {
            threw = std::string(e.what()) == "client gone";
        }
        eng->set_first_token_hook(nullptr);
        // the three decode steps ran: the state continues right after them
        bool continues = true;
        try {
            (void)eng->step(want[3], uint32_t(prompt.size()) + 3, true, nullptr);
        } catch (const std::exception &) {
            continues = false;
        }
        check(threw && hook_calls == 1 && continues, "generate_spec raises a first-token hook error after the generation");
        check(eng->generate_spec(prompt, 4, 0, nullptr) == want, "request after a hook error keeps greedy tokens");
    }

    int checks = 0;
    {
        PrefillCancellation count([&] { ++checks; return false; });
        (void)eng->generate_spec(prompt, 1, 0, nullptr);
    }
    check(checks > 2 * int(cfg.n_layer), "borrowed prefill polls the cancel between lots");
    for (int k = 1; k <= checks; ++k) {
        int seen = 0;
        bool cancelled = false;
        try {
            PrefillCancellation cancel([&] { return ++seen == k; });
            (void)eng->generate_spec(prompt, 1, 0, nullptr);
        } catch (const PrefillCancelled &) {
            cancelled = true;
        }
        check(cancelled, "a cancel at any prefill check stops the borrowed prefill");
        check(banks_at_plan(), "a cancel never leaves a layer on its temporary bank");
        ds41_force_prefill_borrow(*eng, k % 2 == 0, temp);  // the next request with and without lending
        check(eng->generate_spec(prompt, 4, 0, nullptr) == want, "request after a cancel at a prefill check is unchanged");
        ds41_force_prefill_borrow(*eng, true, temp);
    }
    check(banks_at_plan(), "banks are back at their planned size after the requests");
}

// Minimal GGUF v3 writer for standalone OA parity fixtures.
struct OaGgufBuilder {
    std::string kv;
    uint64_t n_kv = 0;
    struct Rec { std::string name; uint32_t type; std::vector<uint64_t> ne; std::vector<uint8_t> data; };
    std::vector<Rec> tensors;
    template <class T> static void put(std::string &s, T v) { s.append(reinterpret_cast<const char *>(&v), sizeof(v)); }
    static void put_str(std::string &s, const std::string &x) { put<uint64_t>(s, x.size()); s += x; }
    void kv_str(const std::string &k, const std::string &v) { put_str(kv, k); put<uint32_t>(kv, 8); put_str(kv, v); ++n_kv; }
    void kv_u32(const std::string &k, uint32_t v) { put_str(kv, k); put<uint32_t>(kv, 4); put<uint32_t>(kv, v); ++n_kv; }
    void kv_f32(const std::string &k, float v) { put_str(kv, k); put<uint32_t>(kv, 6); put<float>(kv, v); ++n_kv; }
    void kv_bool(const std::string &k, bool v) { put_str(kv, k); put<uint32_t>(kv, 7); put<uint8_t>(kv, v ? 1 : 0); ++n_kv; }
    template <class T> void kv_arr(const std::string &k, uint32_t et, const std::vector<T> &v) {
        put_str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, et); put<uint64_t>(kv, v.size());
        for (const auto &x : v) put<T>(kv, x);
        ++n_kv;
    }
    void add_raw(const std::string &name, uint32_t type, std::vector<uint64_t> ne, std::vector<uint8_t> data) {
        tensors.push_back({name, type, std::move(ne), std::move(data)});
    }
    void add_f32(const std::string &name, std::vector<uint64_t> ne, const std::vector<float> &vals) {
        std::vector<uint8_t> b(vals.size() * sizeof(float));
        std::memcpy(b.data(), vals.data(), b.size());
        add_raw(name, GGML_F32, std::move(ne), std::move(b));
    }
    void write(const std::string &path) const {
        constexpr uint32_t align = 32;
        std::string hdr = "GGUF";
        put<uint32_t>(hdr, 3);
        put<uint64_t>(hdr, tensors.size());
        put<uint64_t>(hdr, n_kv);
        hdr += kv;
        uint64_t off = 0;
        std::vector<uint64_t> offs;
        for (const auto &t : tensors) {
            off = (off + align - 1) / align * align;
            offs.push_back(off);
            put_str(hdr, t.name);
            put<uint32_t>(hdr, uint32_t(t.ne.size()));
            for (uint64_t d : t.ne) put<uint64_t>(hdr, d);
            put<uint32_t>(hdr, t.type);
            put<uint64_t>(hdr, off);
            off += t.data.size();
        }
        const uint64_t data_start = (hdr.size() + align - 1) / align * align;
        hdr.resize(size_t(data_start), '\0');
        std::string payload;
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (payload.size() < offs[i]) payload.resize(size_t(offs[i]), '\0');
            payload.append(reinterpret_cast<const char *>(tensors[i].data.data()), tensors[i].data.size());
        }
        std::ofstream out(path, std::ios::binary);
        out.write(hdr.data(), std::streamsize(hdr.size()));
        out.write(payload.data(), std::streamsize(payload.size()));
        if (!out) throw std::runtime_error("failed writing " + path);
    }
};

// End-to-end DS4.1 OA grouped projection parity: Q6_K (3-D), Q5_K (2-D), Q4_K (fallback), and BF16 (fallback)
// with tail rank (19), o_groups=4, width=256, tiny ctx < o_groups, and set_tiled_experts(true) active.
void test_cuda_oa_grouped(const std::string &dir) {
    auto det = [](size_t n, uint32_t seed, float scale = 0.12f) {
        std::vector<float> out(n);
        uint64_t s = uint64_t(seed) * 6364136223846793005ull + 1442695040888963407ull;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            out[i] = float(int32_t((s >> 33) & 0xFFFFu) - 32768) / 32768.0f * scale;
        }
        return out;
    };
    auto make_kquant = [](uint32_t type, int rows, int cols, uint32_t seed) {
        const size_t blk_bytes = type == GGML_Q6_K ? 210u : type == GGML_Q5_K ? 176u : 144u;
        const size_t nb = size_t(rows) * size_t(cols / 256);
        std::vector<uint8_t> raw(nb * blk_bytes);
        uint64_t s = uint64_t(seed) * 6364136223846793005ull + 1442695040888963407ull;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t *p = raw.data() + b * blk_bytes;
            for (size_t i = 0; i < blk_bytes; ++i) {
                s = s * 6364136223846793005ull + 1442695040888963407ull;
                p[i] = uint8_t(s >> 56);
            }
            if (type == GGML_Q6_K) {
                for (int j = 0; j < 16; ++j) p[192 + j] = uint8_t(int8_t(int(p[192 + j] % 31) - 15));
                p[208] = uint8_t(0x40 + (b & 0x3f));
                p[209] = uint8_t((p[209] & 0x80) | 0x0c);  // bounded finite FP16 scale (~2^-12)
            } else {
                p[0] = uint8_t(0x30 + (b & 0x3f));
                p[1] = 0x08;  // bounded finite FP16 d (~2^-13)
                p[2] = uint8_t(0x20 + ((b * 3) & 0x3f));
                p[3] = 0x08;  // bounded finite FP16 dmin (~2^-13)
            }
        }
        return raw;
    };

    constexpr int L = 4, H = 64, V = 16, nh = 8, D = 128, rd = 8, qr = 32, og = 4, orank = 19;
    constexpr int width = nh * D / og, hc = 2, idx_h = 1, idx_d = 32, E = 2, K = 1, F = 64;
    OaGgufBuilder b;
    b.kv_str("general.architecture", "deepseek41");
    b.kv_u32("deepseek41.block_count", L);
    b.kv_u32("deepseek41.embedding_length", H);
    b.kv_u32("deepseek41.attention.head_count", nh);
    b.kv_u32("deepseek41.attention.head_count_kv", 1);
    b.kv_u32("deepseek41.attention.key_length", D);
    b.kv_u32("deepseek41.attention.value_length", D);
    b.kv_u32("deepseek41.rope.dimension_count", rd);
    b.kv_f32("deepseek41.rope.freq_base", 10000.0f);
    b.kv_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    b.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_u32("deepseek41.attention.q_lora_rank", qr);
    b.kv_u32("deepseek41.attention.sliding_window", 8);
    b.kv_u32("deepseek41.attention.output_group_count", og);
    b.kv_u32("deepseek41.attention.output_lora_rank", orank);
    b.kv_u32("deepseek41.hyper_connection.count", hc);
    b.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 4);
    b.kv_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    b.kv_u32("deepseek41.attention.indexer.head_count", idx_h);
    b.kv_u32("deepseek41.attention.indexer.key_length", idx_d);
    b.kv_u32("deepseek41.attention.indexer.top_k", 2);
    b.kv_arr<int32_t>("deepseek41.attention.compress_ratios", 5, std::vector<int32_t>(L, 0));
    b.kv_arr<int32_t>("deepseek41.attention.kv_source_layers", 5, {});
    b.kv_arr<int32_t>("deepseek41.attention.indexer.source_layers", 5, {});
    b.kv_u32("deepseek41.expert_count", E);
    b.kv_u32("deepseek41.expert_used_count", K);
    b.kv_u32("deepseek41.expert_shared_count", 0);
    b.kv_u32("deepseek41.expert_feed_forward_length", F);
    b.kv_u32("deepseek41.expert_gating_func", 4);
    b.kv_f32("deepseek41.expert_weights_scale", 1.0f);
    b.kv_bool("deepseek41.expert_weights_norm", true);

    uint32_t seed = 4100;
    b.add_f32("token_embd.weight", {H, V}, det(H * V, ++seed, 0.25f));
    b.add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    b.add_f32("output.weight", {H, V}, det(H * V, ++seed, 0.25f));
    for (int l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        b.add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        b.add_f32(p + "attn_sinks.weight", {nh}, det(nh, ++seed, 0.2f));
        b.add_f32(p + "attn_q_a.weight", {H, qr}, det(H * qr, ++seed));
        b.add_f32(p + "attn_q_a_norm.weight", {qr}, std::vector<float>(qr, 1.0f));
        b.add_f32(p + "attn_q_b.weight", {qr, nh * D}, det(qr * nh * D, ++seed));
        b.add_f32(p + "attn_kv.weight", {H, D}, det(H * D, ++seed));
        b.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, 1.0f));
        if (l == 0) {
            b.add_raw(p + "attn_output_a.weight", GGML_Q6_K, {width, orank, og},
                      make_kquant(GGML_Q6_K, og * orank, width, ++seed));
        } else if (l == 1) {
            b.add_raw(p + "attn_output_a.weight", GGML_Q5_K, {width, og * orank},
                      make_kquant(GGML_Q5_K, og * orank, width, ++seed));
        } else if (l == 2) {
            b.add_raw(p + "attn_output_a.weight", GGML_Q4_K, {width, orank, og},
                      make_kquant(GGML_Q4_K, og * orank, width, ++seed));
        } else {
            const auto vals = det(size_t(og * orank) * width, ++seed, 0.1f);
            std::vector<uint8_t> bf16(vals.size() * sizeof(uint16_t));
            for (size_t j = 0; j < vals.size(); ++j) {
                uint32_t bits = 0;
                std::memcpy(&bits, &vals[j], sizeof(bits));
                const uint16_t rounded = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                std::memcpy(bf16.data() + j * sizeof(rounded), &rounded, sizeof(rounded));
            }
            b.add_raw(p + "attn_output_a.weight", GGML_BF16, {width, og * orank}, std::move(bf16));
        }
        b.add_f32(p + "attn_output_b.weight", {og * orank, H}, det(size_t(og * orank) * H, ++seed));
        const uint64_t hc_dim = hc * H, hc_mix = (2 + hc) * hc;
        b.add_f32(p + "hc_attn_fn.weight", {hc_dim, hc_mix}, det(hc_dim * hc_mix, ++seed, 0.05f));
        b.add_f32(p + "hc_attn_base.weight", {hc_mix}, det(hc_mix, ++seed, 0.1f));
        b.add_f32(p + "hc_attn_scale.weight", {3}, {0.1f, 0.1f, 0.1f});
        b.add_f32(p + "hc_ffn_fn.weight", {hc_dim, hc_mix}, det(hc_dim * hc_mix, ++seed, 0.05f));
        b.add_f32(p + "hc_ffn_base.weight", {hc_mix}, det(hc_mix, ++seed, 0.1f));
        b.add_f32(p + "hc_ffn_scale.weight", {3}, {0.1f, 0.1f, 0.1f});
        b.add_f32(p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        b.add_f32(p + "ffn_gate_inp.weight", {H, E}, det(H * E, ++seed, 0.2f));
        b.add_f32(p + "exp_probs_b.bias", {E}, {2.0f, -2.0f});
        b.add_f32(p + "ffn_gate_exps.weight", {H, F, E}, det(size_t(H) * F * E, ++seed));
        b.add_f32(p + "ffn_up_exps.weight", {H, F, E}, det(size_t(H) * F * E, ++seed));
        b.add_f32(p + "ffn_down_exps.weight", {F, H, E}, det(size_t(F) * H * E, ++seed));
    }
    const std::string path = dir + "/ds41_oa_grouped.gguf";
    b.write(path);

    const auto g = gguf_open(path);
    const auto cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const std::vector<uint32_t> tokens = {1, 5, 11, 3, 7};
    const std::vector<int32_t> signed_tokens(tokens.begin(), tokens.end());

    auto read_logits = [](Engine &eng) {
        std::vector<float> out(eng.vocab());
        const auto st = cudaMemcpy(out.data(), eng.logits(), out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (st != cudaSuccess) throw std::runtime_error(cudaGetErrorString(st));
        return out;
    };
    auto max_diff = [](const std::vector<float> &a, const float *b) {
        float e = 0.f;
        for (size_t i = 0; i < a.size(); ++i)
            e = std::isfinite(a[i]) ? std::max(e, std::abs(a[i] - b[i])) : INFINITY;
        return e;
    };

    for (bool quant : {false, true}) {
        const std::string tag = quant ? "ref" : "fp32";
        Ds41CpuRef cpu(g, cfg, quant ? Ds41ActQuant::Reference : Ds41ActQuant::None);
        const auto cpu_all = cpu.forward_sequence(signed_tokens);
        auto pf = make_ds41_engine(g, cfg, 16, range, {}, 0, quant, 0, nullptr, false);
        auto dec = make_ds41_engine(g, cfg, 16, range, {}, 0, quant, 0, nullptr, false);
        pf->spec_begin(tokens, 1, 0);
        for (uint32_t t = 0; t < tokens.size(); ++t) dec->step(tokens[t], t, t + 1 == tokens.size(), nullptr);
        const auto pf_lg = read_logits(*pf);
        const auto dec_lg = read_logits(*dec);
        const float *cpu_last = cpu_all.data() + (tokens.size() - 1) * cfg.vocab;
        const float diff_main = max_diff(dec_lg, cpu_last);
        std::fprintf(stderr, "OA grouped (%s) Q6_K/Q5_K/Q4_K/BF16 T=1 vs CPU ref: max_abs_diff=%.6g\n",
                     tag.c_str(), diff_main);
        const float cpu_tol = quant ? 0.1f : 5e-3f;
        check(diff_main <= cpu_tol, "OA grouped (" + tag + ") Q6_K/Q5_K/Q4_K/BF16 T=1 logits match CPU ref");
        check(std::max_element(dec_lg.begin(), dec_lg.end()) - dec_lg.begin() ==
                  std::max_element(cpu_last, cpu_last + cfg.vocab) - cpu_last,
              "OA grouped (" + tag + ") Q6_K/Q5_K/Q4_K/BF16 greedy token agrees with CPU ref");
        check(std::memcmp(dec_lg.data(), pf_lg.data(), size_t(cfg.vocab) * sizeof(float)) == 0,
              "OA grouped (" + tag + ") T=1 decode logits match T>1 prefill bitwise");

        struct TiledGuard {
            bool prev;
            TiledGuard() : prev(tqllm_cuda::is_tiled_experts()) {}
            ~TiledGuard() { tqllm_cuda::set_tiled_experts(prev); }
        } tiled_guard;
        tqllm_cuda::set_tiled_experts(true);
        for (uint32_t t = 0; t < tokens.size(); ++t) dec->step(tokens[t], t, t + 1 == tokens.size(), nullptr);
        const auto tiled_lg = read_logits(*dec);
        tqllm_cuda::set_tiled_experts(tiled_guard.prev);
        check(std::memcmp(tiled_lg.data(), pf_lg.data(), size_t(cfg.vocab) * sizeof(float)) == 0,
              "OA grouped (" + tag + ") T=1 decode logits stay bitwise identical with set_tiled_experts(true)");

        // Tiny context (ctx=2 < o_groups=4) where chunk * max_width < heads * D: checks input_half sizing and fallback safety.
        const std::vector<uint32_t> tiny_tokens = {1, 5};
        auto tiny_pf = make_ds41_engine(g, cfg, 2, range, {}, 0, quant, 0, nullptr, false);
        auto tiny_dec = make_ds41_engine(g, cfg, 2, range, {}, 0, quant, 0, nullptr, false);
        tiny_pf->spec_begin(tiny_tokens, 1, 0);
        tiny_dec->step(tiny_tokens[0], 0, false, nullptr);
        tiny_dec->step(tiny_tokens[1], 1, true, nullptr);
        const auto tiny_pf_lg = read_logits(*tiny_pf);
        const auto tiny_dec_lg = read_logits(*tiny_dec);
        const float diff_tiny = max_diff(tiny_dec_lg, cpu_all.data() + cfg.vocab);
        std::fprintf(stderr, "OA grouped (%s) tiny-ctx T=1 vs CPU ref: max_abs_diff=%.6g\n",
                     tag.c_str(), diff_tiny);
        check(diff_tiny <= cpu_tol, "OA grouped (" + tag + ") tiny-ctx T=1 matches CPU ref");
        check(std::memcmp(tiny_dec_lg.data(), tiny_pf_lg.data(), size_t(cfg.vocab) * sizeof(float)) == 0,
              "OA grouped (" + tag + ") tiny-ctx T=1 matches T=2 prefill bitwise");
    }
}

}  // namespace

int ds41_cuda_candidate_stride_test(const GgufFile &g, const Ds41Config &cfg, Model *split) {
    const int before = g_failures;
    auto engine = make_ds41_engine(g, cfg, 191, {0, uint32_t(cfg.n_layer)});
    auto &gpu = static_cast<Ds41Cuda &>(*engine);
    gpu.set_ignore_eos(true);
    if (gpu.pf_window != 128 || gpu.block_stride != 96 || !ds41_cut(cfg, 4).candidates)
        throw std::logic_error("expected 128-row IQ candidate relay fixture");
    std::vector<uint32_t> ids(191);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 7 + i / 5 + 3) % cfg.vocab);
    auto read_logits = [&] {
        std::vector<float> scores(size_t(cfg.vocab));
        ds41_check(cudaMemcpy(scores.data(), gpu.logits(), scores.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "reading candidate stride logits");
        return scores;
    };

    // Layer 3 forcibly keeps the newest visible block. Layer 5 reads, but never rewrites, its mask.
    auto inspect = [&](int pos, int n, int stride) {
        if (!gpu.pf_work || !gpu.pf_work->cand || gpu.pf_work->win_cap < n)
            throw std::logic_error("IQ candidate work not retained");
        check(static_cast<const void *>(gpu.pf_work->q) == static_cast<const void *>(gpu.pf_work->down_b),
              "disjoint prefill q and down_b share storage");
        std::vector<uint8_t> bytes(size_t(n) * stride);
        ds41_check(cudaMemcpy(bytes.data(), gpu.pf_work->cand, bytes.size(), cudaMemcpyDeviceToHost), "reading mask");
        check(bytes[pos / 2] == 1, "IQ fixture emitted a nonempty candidate mask");
        bool packed = true;
        for (int t = 0; t < n; ++t) {
            const auto *row = bytes.data() + size_t(t) * stride;
            const int newest = (pos + t) / 2;
            packed &= row[newest] == 1 && std::count(row, row + newest + 1, 1) == std::min(2, newest + 1) &&
                      std::count(row + newest + 1, row + stride, 0) == stride - newest - 1;
        }
        check(packed, "packed IQ mask pos=" + std::to_string(pos) + " stride=" + std::to_string(stride));
        const int last = pos + n - 1, row = (n - 1) % gpu.index_group;
        float newest = 0;
        ds41_check(cudaMemcpy(&newest, gpu.block_max + row * 96 + last / 2, sizeof(float), cudaMemcpyDeviceToHost),
                   "reading block maximum");
        check(newest == INFINITY && gpu.max_compressed == 191 && gpu.work_shape().block_stride == 96,
              "block maxima and planning retain full pitch");
    };
    // Compare these exact rows against the unmodified engine, even if both split and local regress together.
    auto record = [&](int end, uint32_t token) {
        const auto scores = read_logits();
        check(std::all_of(scores.begin(), scores.end(), [](float v) { return std::isfinite(v); }), "finite IQ logits");
        if (!split) {
            std::fprintf(stderr, "ds41_candidate end %d token %u", end, token);
            for (float v : scores) std::fprintf(stderr, " %a", double(v));
            std::fprintf(stderr, "\n");
        }
        return scores;
    };
    // 96 x 48 -> 95 x 96 (more bytes) -> 128 x 65 (fewer bytes, more rows).
    gpu.spec_begin({ids.begin(), ids.begin() + 96}, 1, 0);
    check(gpu.prefix_reuse(0, ids) == 96, "IQ full-context request resumes at 96");
    gpu.spec_begin(ids, 1, 0);
    inspect(96, 95, 96);
    record(191, gpu.spec_tokens(0).at(0));
    const uint8_t *grown = nullptr;
    auto request = [&](int end) {
        const std::vector<uint32_t> prompt(ids.begin(), ids.begin() + end);
        const int stride = (end + 1) / 2;
        gpu.spec_abort(0);
        gpu.chunked_prefill()->spec_prefill_begin(prompt, 2, 0);
        if (!gpu.pf_work || gpu.pf_work->win_cap < 128) throw std::logic_error("candidate reuse missed row growth");
        if (end == 135) grown = gpu.pf_work->cand;
        if (end == 129 && grown) check(gpu.pf_work->cand == grown, "shrink reuses larger candidate storage");
        check(gpu.chunked_prefill()->spec_prefill_step(), "IQ first window leaves a tail");
        inspect(0, 128, stride);
        check(!gpu.chunked_prefill()->spec_prefill_step(), "IQ second window completes");
        inspect(128, end - 128, stride);
        const auto ref = record(end, gpu.spec_tokens(0).at(0));
        check(gpu.spec_advance() == (end < 191), "IQ decode stops at full context");
        if (end < 191) record(end + 1, gpu.spec_tokens(0).at(1));
        if (split) {
            split->spec_abort(0);
            split->spec_begin(prompt, 2, 0);
            std::vector<float> got;
            check(split->first_logits(got) && got.size() == ref.size() &&
                  !std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)), "cut 4 IQ logits bits");
            check(split->spec_advance() == (end < 191) && split->spec_tokens(0) == gpu.spec_tokens(0), "cut 4 IQ tokens");
        }
    };
    for (int end : {129, 135, 129}) request(end);
    const std::vector<uint32_t> prefix(ids.begin(), ids.begin() + 5), tail(ids.begin() + 5, ids.begin() + 135);
    gpu.prefill_state(prefix, 0);
    gpu.prefill_state(tail, 5);
    inspect(133, 2, 68);
    const auto token = gpu.step(ids[135], 135, true, nullptr);
    record(136, token);
    if (split) {
        split->prefill_state(prefix, 0);
        split->prefill_state(tail, 5);
        check(split->forward(ids[135], 135, true) == token, "cut 4 IQ decode after 5 + 130");
    }
    request(191);
    if (split) split->spec_abort(0);
    return g_failures - before;
}

void test_prefill_attn_chunk_and_hoist(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const uint32_t ctx = 1152;
    const int n = 1024;  // > kDs41AttnChunk (960): covers 960 + 64 tail, hoisted ob, swa_step, parallel gather >= 64
    std::vector<uint32_t> prompt(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) prompt[size_t(i)] = uint32_t((i * 5 + i / 13 + 2) % cfg.vocab);

    auto ref = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
    auto eng = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
    ref->set_ignore_eos(true);
    eng->set_ignore_eos(true);
    ds41_set_prefill_window(*ref, 128);
    auto &ds = static_cast<Ds41Cuda &>(*eng);

    // the logits of the prompt's last row, then the greedy tokens
    auto run = [&](Engine &e, std::vector<float> &first) {
        e.chunked_prefill()->spec_prefill_begin(prompt, 4, -1);
        while (e.chunked_prefill()->spec_prefill_step()) {}
        check(e.first_logits(first) && first.size() == size_t(cfg.vocab), "960-chunk prefill first_logits ready");
        while (e.spec_advance()) {}
        return e.spec_finish(nullptr);
    };
    std::vector<float> l_ref, l_got;
    const auto want = run(*ref, l_ref);
    const auto got = run(*eng, l_got);
    check(ds.pf_work && ds.pf_work->attn_chunk == 960, "prefill attn_chunk reaches 960 for n=1024");
    check(ds.pf_work && static_cast<const void *>(ds.pf_work->o_mid) == static_cast<const void *>(ds.pf_work->q),
          "prefill o_mid aliases disjoint q buffer");
    check(got == want, "960-chunk aliased-q prefill matches 128-window tokens");
    std::vector<float> l_cpu;
    {
        Ds41CpuRef cpu(g, cfg, Ds41ActQuant::Reference);
        const auto all = cpu.forward_sequence(std::vector<int32_t>(prompt.begin(), prompt.end()));
        l_cpu.assign(all.end() - cfg.vocab, all.end());
    }
    auto max_abs = [](const std::vector<float> &a, const std::vector<float> &b) {
        float m = a.size() == b.size() ? 0.f : std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            const float d = std::fabs(a[i] - b[i]);
            m = std::isfinite(d) ? std::max(m, d) : std::numeric_limits<float>::infinity();
        }
        return m;
    };
    // #384: cuBLAS multiplies the FP32 projections of 128 and of 1024 rows with different kernels or tiles, so layer 0 already
    // differs by 6e-7. The int8 activations, the FP8 K/V and the top-k picks turn such a difference into a step in the
    // logits: one-ulp noise on the embeddings moves either path by up to 0.032 (RTX 5080, sm_120). So the limits are those of
    // #343: 0.08 for each path against the CPU FP32 reference, 0.15 between the two.
    const float d_ref = max_abs(l_cpu, l_ref), d_got = max_abs(l_cpu, l_got), d_two = max_abs(l_ref, l_got);
    std::fprintf(stderr, "prefill attn_chunk=960 aliased-q n=1024 logits: vs CPU %.6g (128 window %.6g), vs 128 window %.6g\n", d_got, d_ref, d_two);
    check(d_ref < 0.08f, "128-window prefill logits vs CPU reference");
    check(d_got < 0.08f, "960-chunk aliased-q prefill logits vs CPU reference");
    check(d_two < 0.15f, "960-chunk aliased-q prefill logits vs 128-window prefill");
}

void test_decode_graphs_and_fallback(const std::string &dir) {
    if (!has_mma_m16n8()) return;
    auto det = [](size_t n, uint32_t seed, float scale = 0.08f) {
        std::vector<float> out(n);
        uint64_t s = uint64_t(seed) * 6364136223846793005ull + 1442695040888963407ull;
        for (size_t i = 0; i < n; ++i) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            out[i] = float(int32_t((s >> 33) & 0xFFFFu) - 32768) / 32768.0f * scale;
        }
        return out;
    };
    auto make_iq1s = [](int rows, int cols, int E, uint32_t seed) {
        const size_t nb = size_t(E) * size_t(rows) * size_t(cols / 256);
        std::vector<uint8_t> raw(nb * 50u);
        uint64_t s = uint64_t(seed) * 6364136223846793005ull + 1442695040888963407ull;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t *p = raw.data() + b * 50u;
            for (size_t i = 0; i < 50u; ++i) {
                s = s * 6364136223846793005ull + 1442695040888963407ull;
                p[i] = uint8_t(s >> 56);
            }
            const uint16_t d = uint16_t((10u << 10) | (uint32_t(b) & 0x1FFu));
            std::memcpy(p, &d, 2);
        }
        return raw;
    };

    constexpr int L = 2, H = 256, F = 256, V = 32, nh = 16, D = 512, rd = 64, qr = 64, orank = 64;
    constexpr int hc = 4, idx_h = 32, idx_d = 128, E = 4, K = 2, win = 128, topk = 16, cand_blk = 8;
    OaGgufBuilder b;
    b.kv_str("general.architecture", "deepseek41");
    b.kv_u32("deepseek41.block_count", L);
    b.kv_u32("deepseek41.embedding_length", H);
    b.kv_u32("deepseek41.attention.head_count", nh);
    b.kv_u32("deepseek41.attention.head_count_kv", 1);
    b.kv_u32("deepseek41.attention.key_length", D);
    b.kv_u32("deepseek41.attention.value_length", D);
    b.kv_u32("deepseek41.rope.dimension_count", rd);
    b.kv_f32("deepseek41.rope.freq_base", 10000.0f);
    b.kv_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    b.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_u32("deepseek41.attention.q_lora_rank", qr);
    b.kv_u32("deepseek41.attention.sliding_window", win);
    b.kv_u32("deepseek41.attention.output_group_count", 1);
    b.kv_u32("deepseek41.attention.output_lora_rank", orank);
    b.kv_u32("deepseek41.hyper_connection.count", hc);
    b.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 4);
    b.kv_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    b.kv_u32("deepseek41.attention.indexer.head_count", idx_h);
    b.kv_u32("deepseek41.attention.indexer.key_length", idx_d);
    b.kv_u32("deepseek41.attention.indexer.top_k", topk);
    b.kv_u32("deepseek41.attention.indexer.candidate_block_size", cand_blk);
    b.kv_u32("deepseek41.attention.indexer.candidate_top_k_blocks", 8);
    b.kv_arr<int32_t>("deepseek41.attention.compress_ratios", 5, {2, 2});
    b.kv_arr<int32_t>("deepseek41.attention.kv_source_layers", 5, {0});
    b.kv_arr<int32_t>("deepseek41.attention.indexer.source_layers", 5, {0});
    b.kv_u32("deepseek41.expert_count", E);
    b.kv_u32("deepseek41.expert_used_count", K);
    b.kv_u32("deepseek41.expert_shared_count", 1);
    b.kv_u32("deepseek41.expert_feed_forward_length", F);
    b.kv_u32("deepseek41.expert_gating_func", 4);
    b.kv_f32("deepseek41.expert_weights_scale", 1.0f);
    b.kv_bool("deepseek41.expert_weights_norm", true);

    uint32_t seed = 8200;
    b.add_f32("token_embd.weight", {H, V}, det(H * V, ++seed, 0.2f));
    b.add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    b.add_f32("output.weight", {H, V}, det(H * V, ++seed, 0.2f));
    for (int l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        b.add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        b.add_f32(p + "attn_sinks.weight", {nh}, det(nh, ++seed, 0.1f));
        b.add_f32(p + "attn_q_a.weight", {H, qr}, det(H * qr, ++seed));
        b.add_f32(p + "attn_q_a_norm.weight", {qr}, std::vector<float>(qr, 1.0f));
        b.add_f32(p + "attn_q_b.weight", {qr, nh * D}, det(qr * nh * D, ++seed, 0.04f));
        b.add_f32(p + "attn_kv.weight", {H, D}, det(H * D, ++seed));
        b.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, 1.0f));
        b.add_f32(p + "attn_output_a.weight", {nh * D, orank}, det(size_t(nh) * D * orank, ++seed, 0.03f));
        b.add_f32(p + "attn_output_b.weight", {orank, H}, det(size_t(orank) * H, ++seed));
        if (l == 0) {
            b.add_f32(p + "attn_compressor_kv.weight", {H, D}, det(H * D, ++seed));
            b.add_f32(p + "attn_compressor_gate.weight", {H, D}, det(H * D, ++seed));
            b.add_f32(p + "attn_compressor_norm.weight", {D}, std::vector<float>(D, 1.0f));
            b.add_f32(p + "indexer.attn_k.weight", {D, idx_d}, det(D * idx_d, ++seed));
            b.add_f32(p + "indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
            b.add_f32(p + "indexer.attn_q_b.weight", {qr, idx_h * idx_d}, det(qr * idx_h * idx_d, ++seed, 0.04f));
            b.add_f32(p + "indexer.proj.weight", {H, idx_h}, det(H * idx_h, ++seed));
        }
        const uint64_t hc_dim = hc * H, hc_mix = (2 + hc) * hc;
        b.add_f32(p + "hc_attn_fn.weight", {hc_dim, hc_mix}, det(hc_dim * hc_mix, ++seed, 0.04f));
        b.add_f32(p + "hc_attn_base.weight", {hc_mix}, det(hc_mix, ++seed, 0.1f));
        b.add_f32(p + "hc_attn_scale.weight", {3}, {0.1f, 0.1f, 0.1f});
        b.add_f32(p + "hc_ffn_fn.weight", {hc_dim, hc_mix}, det(hc_dim * hc_mix, ++seed, 0.04f));
        b.add_f32(p + "hc_ffn_base.weight", {hc_mix}, det(hc_mix, ++seed, 0.1f));
        b.add_f32(p + "hc_ffn_scale.weight", {3}, {0.1f, 0.1f, 0.1f});
        b.add_f32(p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        b.add_f32(p + "ffn_gate_inp.weight", {H, E}, det(H * E, ++seed, 0.15f));
        b.add_f32(p + "exp_probs_b.bias", {E}, det(E, ++seed, 0.2f));
        b.add_f32(p + "ffn_gate_shexp.weight", {H, F}, det(H * F, ++seed));
        b.add_f32(p + "ffn_up_shexp.weight", {H, F}, det(H * F, ++seed));
        b.add_f32(p + "ffn_down_shexp.weight", {F, H}, det(F * H, ++seed));
        b.add_raw(p + "ffn_gate_exps.weight", GGML_IQ1_S, {H, F, E}, make_iq1s(F, H, E, ++seed));
        b.add_raw(p + "ffn_up_exps.weight", GGML_IQ1_S, {H, F, E}, make_iq1s(F, H, E, ++seed));
        b.add_raw(p + "ffn_down_exps.weight", GGML_IQ1_S, {F, H, E}, make_iq1s(H, F, E, ++seed));
    }
    const std::string path = dir + "/ds41_decode_graphs.gguf";
    b.write(path);

    const auto g = gguf_open(path);
    const auto cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    constexpr uint32_t ctx = 256;
    std::vector<uint32_t> prompt(136);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 7 + 3) % V);

    auto run_decode = [&](bool disable_graphs, bool drop_bank_mid, bool inject_fail,
                          std::vector<float> &final_logits) {
        auto eng = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        eng->set_ignore_eos(true);
        auto &ds = static_cast<Ds41Cuda &>(*eng);
        ds.set_decode_graphs_disabled(disable_graphs);
        ds.spec_begin(prompt, 1, 0);
        uint32_t cur = ds.spec_tokens(0).at(0);
        std::vector<uint32_t> toks = {cur};
        if (inject_fail) ds.fail_next_graph_capture = true;
        for (int s = 0; s < 6; ++s) {
            if (drop_bank_mid && s == 2) ds.bank->release_bank(0);
            cur = ds.step(cur, uint32_t(prompt.size()) + uint32_t(s), true, nullptr);
            toks.push_back(cur);
            if (inject_fail && s == 0) {
                check(ds.decode_graphs_disabled(), "graph capture failure disables decode graphs");
                for (const auto &dg : ds.decode_graphs)
                    check(!dg.pre[0] && !dg.pre[1] && !dg.moe_hit,
                          "graph capture failure clears all decode graphs");
            }
        }
        if (!disable_graphs && !inject_fail) {
            const auto &dg0 = ds.decode_graphs.at(0);
            check(dg0.pre[0] && dg0.pre[1] && dg0.moe_hit,
                  "graphed decode captured merged pre[0], pre[1], and moe_hit graphs");
        }
        final_logits.resize(size_t(V));
        ds41_check(cudaMemcpy(final_logits.data(), eng->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost),
                   "reading decode graph test logits");
        return toks;
    };

    std::vector<float> l_eager, l_graph, l_fail;
    const auto t_eager = run_decode(/*disable_graphs=*/true, false, false, l_eager);
    const auto t_graph = run_decode(/*disable_graphs=*/false, /*drop_bank_mid=*/true, false, l_graph);
    const auto t_fail = run_decode(/*disable_graphs=*/false, false, /*inject_fail=*/true, l_fail);
    check(t_graph == t_eager && std::memcmp(l_graph.data(), l_eager.data(), size_t(V) * sizeof(float)) == 0,
          "graphed decode matches eager bitwise across parity flip & bank drop");
    check(t_fail == t_eager && std::memcmp(l_fail.data(), l_eager.data(), size_t(V) * sizeof(float)) == 0,
          "decode after injected graph capture failure matches eager bitwise");

    // Multi-token verify CUDA graph parity across n in {2, 3, 5}, odd & even pos, partial commit rewind, and failure fallback.
    {
        auto run_verify = [&](bool disable_graphs, bool inject_fail, std::vector<float> &final_logits) {
            auto eng = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
            eng->set_ignore_eos(true);
            auto &ds = static_cast<Ds41Cuda &>(*eng);
            ds.set_decode_graphs_disabled(disable_graphs);
            ds.spec_begin(prompt, 1, 0);
            uint32_t cur = ds.spec_tokens(0).at(0), pos = uint32_t(prompt.size());
            std::vector<uint32_t> out = {cur};
            if (inject_fail) ds.fail_next_graph_capture = true;
            const std::pair<int, int> plan[] = {{3, 1}, {3, 2}, {3, 3}, {2, 1}, {2, 2}, {5, 1}, {5, 3}};
            for (size_t si = 0; si < sizeof(plan) / sizeof(plan[0]); ++si) {
                const int vn = plan[si].first, ck = plan[si].second;
                std::vector<uint32_t> batch(size_t(vn), 0u), next(size_t(vn), 0u);
                batch[0] = cur;
                for (int i = 1; i < vn; ++i) batch[size_t(i)] = uint32_t((cur + uint32_t(i * 5 + si)) % V);
                ds.forward_verify(batch.data(), int(pos), vn, next.data(), /*client=*/false);
                ds.commit_verify(ck);
                pos += uint32_t(ck); cur = next[size_t(ck - 1)];
                out.insert(out.end(), next.begin(), next.end());
                if (inject_fail && si == 0) {
                    check(ds.decode_graphs_disabled(), "verify graph capture failure disables graphs");
                    for (const auto &dg : ds.decode_graphs)
                        for (const auto &vg : dg.verify) check(!vg.pre[0] && !vg.pre[1], "verify fail clears");
                }
            }
            if (!disable_graphs && !inject_fail) {
                const auto &v = ds.decode_graphs.at(0).verify;
                check(v[0].pre[0] && v[0].pre[1] && v[1].pre[0] && v[1].pre[1] && v[3].pre[0] && v[3].pre[1],
                      "graphed verify captured merged pre[0/1] for n=2,3,5");
            }
            final_logits.resize(size_t(V));
            ds41_check(cudaMemcpy(final_logits.data(), eng->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost), "verify logits");
            return out;
        };
        std::vector<float> vl_e, vl_g, vl_f;
        const auto vt_e = run_verify(true, false, vl_e), vt_g = run_verify(false, false, vl_g), vt_f = run_verify(false, true, vl_f);
        check(vt_g == vt_e && std::memcmp(vl_g.data(), vl_e.data(), size_t(V) * sizeof(float)) == 0, "graphed verify matches eager bitwise");
        check(vt_f == vt_e && std::memcmp(vl_f.data(), vl_e.data(), size_t(V) * sizeof(float)) == 0, "verify fallback matches eager bitwise");

        // Selective invalidation via BankOwner ops.stale (lend_device_memory / return_device_memory):
        // clears dg.moe_hit while preserving dg.pre[0/1] and dg.verify[*].pre[0/1] live and bitwise exact.
        {
            auto run_stale = [&](bool disable_graphs, std::vector<float> &out_logits) {
                auto eng = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
                eng->set_ignore_eos(true);
                auto &ds = static_cast<Ds41Cuda &>(*eng);
                ds.set_decode_graphs_disabled(disable_graphs);
                ds.spec_begin(prompt, 1, 0);
                uint32_t cur = ds.spec_tokens(0).at(0), pos = uint32_t(prompt.size());
                std::vector<uint32_t> toks = {cur};
                auto do_round = [&](uint32_t salt) {
                    for (int s = 0; s < 2; ++s) { cur = ds.step(cur, pos++, true, nullptr); toks.push_back(cur); }
                    for (int vi = 0; vi < 2; ++vi) {
                        uint32_t vb[2] = {cur, uint32_t((cur + salt + uint32_t(vi)) % V)}, vn[2] = {};
                        ds.forward_verify(vb, int(pos), 2, vn, false);
                        ds.commit_verify(1);
                        cur = vn[0]; ++pos; toks.push_back(cur);
                    }
                };
                auto pre_live = [](const Ds41Cuda::DecodeLayerGraphs &dg, bool both) {
                    return dg.pre[0].live() && dg.verify[0].pre[0].live() && (!both || (dg.pre[1].live() && dg.verify[0].pre[1].live()));
                };
                do_round(3u);
                if (!disable_graphs) {
                    const auto &dg0 = ds.decode_graphs.at(0), &dg1 = ds.decode_graphs.at(1);
                    check(pre_live(dg0, true) && dg0.moe_hit.live() && pre_live(dg1, false) && dg1.moe_hit.live(),
                          "selective stale test: pre and moe_hit live on layers 0 & 1 before lend");
                    const int lent = ds.lend_device_memory(size_t(1) << 50);
                    check(lent > 0 && !dg0.moe_hit && !dg1.moe_hit && pre_live(dg0, true) && pre_live(dg1, false),
                          "selective stale: lend_device_memory clears moe_hit while preserving decode & verify pre graphs");
                    ds.return_device_memory();
                    check(!dg0.moe_hit && !dg1.moe_hit && pre_live(dg0, true) && pre_live(dg1, false),
                          "selective stale: return_device_memory keeps pre graphs live");
                }
                do_round(5u);
                if (!disable_graphs) {
                    const auto &dg0 = ds.decode_graphs.at(0), &dg1 = ds.decode_graphs.at(1);
                    check(dg0.moe_hit.live() && dg1.moe_hit.live() && pre_live(dg0, true) && pre_live(dg1, false),
                          "selective stale: moe_hit recaptures and preserved decode/verify pre replay cleanly after return");
                }
                out_logits.resize(size_t(V));
                ds41_check(cudaMemcpy(out_logits.data(), eng->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost), "stale logits");
                return toks;
            };
            std::vector<float> sl_e, sl_g;
            const auto st_e = run_stale(true, sl_e);
            const auto st_g = run_stale(false, sl_g);
            check(st_g == st_e && std::memcmp(sl_g.data(), sl_e.data(), size_t(V) * sizeof(float)) == 0,
                  "selective stale invalidation matches eager bitwise after lend/return");
        }

        // Verify(4) vs sequential step() exact parity across split-K, IQ1_S (mt=1 & mt=2), and Q5_K dense mixes (rq=true).
        g_failures += ds41_check_verify_parity(g, cfg, ctx, prompt, 2, "verify(4) matches sequential step() bitwise under split-K");

        // H=1024, F=1024: triggers k_iq_vec_matvec (mt=2), MMA u4h (mt=1), and Q5_K dense weights.
        {
            auto make_kquant = [](uint32_t type, int rows, int cols, uint32_t seed) {
                const size_t blk_bytes = type == GGML_Q6_K ? 210u : type == GGML_Q5_K ? 176u : 144u;
                const size_t nb = size_t(rows) * size_t(cols / 256);
                std::vector<uint8_t> raw(nb * blk_bytes);
                uint64_t s = uint64_t(seed) * 6364136223846793005ull + 1442695040888963407ull;
                for (size_t b = 0; b < nb; ++b) {
                    uint8_t *p = raw.data() + b * blk_bytes;
                    for (size_t i = 0; i < blk_bytes; ++i) {
                        s = s * 6364136223846793005ull + 1442695040888963407ull;
                        p[i] = uint8_t(s >> 56);
                    }
                    p[0] = uint8_t(0x30 + (b & 0x3f));
                    p[1] = 0x08;
                    p[2] = uint8_t(0x20 + ((b * 3) & 0x3f));
                    p[3] = 0x08;
                }
                return raw;
            };
            constexpr int BH = 1024, BF = 1024, BQR = 256, BOR = 256;
            OaGgufBuilder bb;
            bb.kv_str("general.architecture", "deepseek41");
            bb.kv_u32("deepseek41.block_count", L);
            bb.kv_u32("deepseek41.embedding_length", BH);
            bb.kv_u32("deepseek41.attention.head_count", nh);
            bb.kv_u32("deepseek41.attention.head_count_kv", 1);
            bb.kv_u32("deepseek41.attention.key_length", D);
            bb.kv_u32("deepseek41.attention.value_length", D);
            bb.kv_u32("deepseek41.rope.dimension_count", rd);
            bb.kv_f32("deepseek41.rope.freq_base", 10000.0f);
            bb.kv_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
            bb.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
            bb.kv_u32("deepseek41.attention.q_lora_rank", BQR);
            bb.kv_u32("deepseek41.attention.sliding_window", win);
            bb.kv_u32("deepseek41.attention.output_group_count", 1);
            bb.kv_u32("deepseek41.attention.output_lora_rank", BOR);
            bb.kv_u32("deepseek41.hyper_connection.count", hc);
            bb.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 4);
            bb.kv_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
            bb.kv_u32("deepseek41.attention.indexer.head_count", idx_h);
            bb.kv_u32("deepseek41.attention.indexer.key_length", idx_d);
            bb.kv_u32("deepseek41.attention.indexer.top_k", topk);
            bb.kv_u32("deepseek41.attention.indexer.candidate_block_size", cand_blk);
            bb.kv_u32("deepseek41.attention.indexer.candidate_top_k_blocks", 8);
            bb.kv_arr<int32_t>("deepseek41.attention.compress_ratios", 5, {2, 2});
            bb.kv_arr<int32_t>("deepseek41.attention.kv_source_layers", 5, {0});
            bb.kv_arr<int32_t>("deepseek41.attention.indexer.source_layers", 5, {0});
            bb.kv_u32("deepseek41.expert_count", E);
            bb.kv_u32("deepseek41.expert_used_count", K);
            bb.kv_u32("deepseek41.expert_shared_count", 1);
            bb.kv_u32("deepseek41.expert_feed_forward_length", BF);
            bb.kv_u32("deepseek41.expert_gating_func", 4);
            bb.kv_f32("deepseek41.expert_weights_scale", 1.0f);
            bb.kv_bool("deepseek41.expert_weights_norm", true);
            uint32_t bseed = 9200;
            bb.add_f32("token_embd.weight", {BH, V}, det(BH * V, ++bseed, 0.2f));
            bb.add_f32("output_norm.weight", {BH}, std::vector<float>(BH, 1.0f));
            bb.add_raw("output.weight", GGML_Q5_K, {BH, V}, make_kquant(GGML_Q5_K, V, BH, ++bseed));
            for (int l = 0; l < L; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                bb.add_f32(p + "attn_norm.weight", {BH}, std::vector<float>(BH, 1.0f));
                bb.add_f32(p + "attn_sinks.weight", {nh}, det(nh, ++bseed, 0.1f));
                bb.add_raw(p + "attn_q_a.weight", GGML_Q5_K, {BH, BQR}, make_kquant(GGML_Q5_K, BQR, BH, ++bseed));
                bb.add_f32(p + "attn_q_a_norm.weight", {BQR}, std::vector<float>(BQR, 1.0f));
                bb.add_raw(p + "attn_q_b.weight", GGML_Q5_K, {BQR, nh * D}, make_kquant(GGML_Q5_K, nh * D, BQR, ++bseed));
                bb.add_raw(p + "attn_kv.weight", GGML_Q5_K, {BH, D}, make_kquant(GGML_Q5_K, D, BH, ++bseed));
                bb.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, 1.0f));
                bb.add_raw(p + "attn_output_a.weight", GGML_Q5_K, {nh * D, BOR}, make_kquant(GGML_Q5_K, BOR, nh * D, ++bseed));
                bb.add_raw(p + "attn_output_b.weight", GGML_Q5_K, {BOR, BH}, make_kquant(GGML_Q5_K, BH, BOR, ++bseed));
                if (l == 0) {
                    bb.add_f32(p + "attn_compressor_kv.weight", {BH, D}, det(BH * D, ++bseed));
                    bb.add_f32(p + "attn_compressor_gate.weight", {BH, D}, det(BH * D, ++bseed));
                    bb.add_f32(p + "attn_compressor_norm.weight", {D}, std::vector<float>(D, 1.0f));
                    bb.add_f32(p + "indexer.attn_k.weight", {D, idx_d}, det(D * idx_d, ++bseed));
                    bb.add_f32(p + "indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
                    bb.add_f32(p + "indexer.attn_q_b.weight", {BQR, idx_h * idx_d}, det(BQR * idx_h * idx_d, ++bseed, 0.04f));
                    bb.add_f32(p + "indexer.proj.weight", {BH, idx_h}, det(BH * idx_h, ++bseed));
                }
                const uint64_t hc_dim = hc * BH, hc_mix = (2 + hc) * hc;
                bb.add_f32(p + "hc_attn_fn.weight", {hc_dim, hc_mix}, det(hc_dim * hc_mix, ++bseed, 0.04f));
                bb.add_f32(p + "hc_attn_base.weight", {hc_mix}, det(hc_mix, ++bseed, 0.1f));
                bb.add_f32(p + "hc_attn_scale.weight", {3}, {0.1f, 0.1f, 0.1f});
                bb.add_f32(p + "hc_ffn_fn.weight", {hc_dim, hc_mix}, det(hc_dim * hc_mix, ++bseed, 0.04f));
                bb.add_f32(p + "hc_ffn_base.weight", {hc_mix}, det(hc_mix, ++bseed, 0.1f));
                bb.add_f32(p + "hc_ffn_scale.weight", {3}, {0.1f, 0.1f, 0.1f});
                bb.add_f32(p + "ffn_norm.weight", {BH}, std::vector<float>(BH, 1.0f));
                bb.add_f32(p + "ffn_gate_inp.weight", {BH, E}, det(BH * E, ++bseed, 0.15f));
                bb.add_f32(p + "exp_probs_b.bias", {E}, det(E, ++bseed, 0.2f));
                bb.add_raw(p + "ffn_gate_shexp.weight", GGML_Q5_K, {BH, BF}, make_kquant(GGML_Q5_K, BF, BH, ++bseed));
                bb.add_raw(p + "ffn_up_shexp.weight", GGML_Q5_K, {BH, BF}, make_kquant(GGML_Q5_K, BF, BH, ++bseed));
                bb.add_raw(p + "ffn_down_shexp.weight", GGML_Q5_K, {BF, BH}, make_kquant(GGML_Q5_K, BH, BF, ++bseed));
                bb.add_raw(p + "ffn_gate_exps.weight", GGML_IQ1_S, {BH, BF, E}, make_iq1s(BF, BH, E, ++bseed));
                bb.add_raw(p + "ffn_up_exps.weight", GGML_IQ1_S, {BH, BF, E}, make_iq1s(BF, BH, E, ++bseed));
                bb.add_raw(p + "ffn_down_exps.weight", GGML_IQ1_S, {BF, BH, E}, make_iq1s(BH, BF, E, ++bseed));
            }
            const std::string bpath = dir + "/ds41_1024_verify_parity.gguf";
            bb.write(bpath);
            const auto bg = gguf_open(bpath);
            const auto bcfg = ds41_parse_config(bg);
            g_failures += ds41_check_verify_parity(bg, bcfg, ctx, prompt, 2, "H=1024 IQ1_S+Q5_K mt=2 verify(4) parity");
            g_failures += ds41_check_verify_parity(bg, bcfg, ctx, prompt, 1, "H=1024 IQ1_S+Q5_K mt=1 verify(4) parity");
            std::filesystem::remove(bpath);
        }
    }

    // Short-context indexer boundary (non-cand_src topk-source layer with mv <= top_k crossing to mv > top_k):
    // must graph BOTH sides (lightweight k_idx_topk-only below top_k, full TC scorer above top_k) and match eager bitwise.
    {
        auto bnd_cfg = cfg;
        bnd_cfg.indexer_top_k = 70;  // prompt.size()=136 -> mv=68 <= 70; crosses to mv=71 > 70 at pos=141 (n=1) / pos=139 (n=3)
        auto run_bnd_decode = [&](bool disable_graphs, std::vector<float> &final_logits) {
            auto eng = make_ds41_engine(g, bnd_cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
            eng->set_ignore_eos(true);
            auto &ds = static_cast<Ds41Cuda &>(*eng);
            ds.set_decode_graphs_disabled(disable_graphs);
            ds.spec_begin(prompt, 1, 0);
            uint32_t cur = ds.spec_tokens(0).at(0);
            std::vector<uint32_t> toks = {cur};
            for (int s = 0; s < 10; ++s) {
                cur = ds.step(cur, uint32_t(prompt.size()) + uint32_t(s), true, nullptr);
                toks.push_back(cur);
                if (!disable_graphs && s == 1) {
                    const auto &dg0 = ds.decode_graphs.at(0);
                    check(dg0.pre[0] && dg0.pre[1] && dg0.pre[0].key() == Ds41Cuda::kPreGraphKeyValid &&
                              dg0.pre[1].key() == Ds41Cuda::kPreGraphKeyValid,
                          "short-context decode captures lightweight pre[0/1] graphs when mv <= top_k");
                }
            }
            if (!disable_graphs) {
                const auto &dg0 = ds.decode_graphs.at(0);
                check(dg0.pre[0] && dg0.pre[1] && (dg0.pre[0].key() & Ds41Cuda::kPreGraphKeyIdxIq) != 0 &&
                          (dg0.pre[1].key() & Ds41Cuda::kPreGraphKeyIdxIq) != 0,
                      "short-context decode recaptures full indexer pre[0/1] graphs after crossing mv > top_k");
            }
            final_logits.resize(size_t(V));
            ds41_check(cudaMemcpy(final_logits.data(), eng->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost),
                       "reading boundary decode logits");
            return toks;
        };
        std::vector<float> bd_e, bd_g;
        const auto bt_e = run_bnd_decode(true, bd_e);
        const auto bt_g = run_bnd_decode(false, bd_g);
        check(bt_g == bt_e && std::memcmp(bd_g.data(), bd_e.data(), size_t(V) * sizeof(float)) == 0,
              "short-context graphed decode matches eager bitwise across mv <= top_k -> mv > top_k boundary");

        auto run_bnd_verify = [&](bool disable_graphs, std::vector<float> &final_logits) {
            auto eng = make_ds41_engine(g, bnd_cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
            eng->set_ignore_eos(true);
            auto &ds = static_cast<Ds41Cuda &>(*eng);
            ds.set_decode_graphs_disabled(disable_graphs);
            ds.spec_begin(prompt, 1, 0);
            uint32_t cur = ds.spec_tokens(0).at(0), pos = uint32_t(prompt.size());
            std::vector<uint32_t> out = {cur};
            // pos=136 (mv_hi=69,p=0), 137 (mv_hi=70,p=1), 139 (straddles 70->71,p=1), 140 (mv_hi=71,p=0), 142 (mv_hi=72,p=0)
            const std::pair<int, int> plan[] = {{3, 1}, {3, 2}, {3, 1}, {3, 2}, {3, 2}};
            for (size_t si = 0; si < sizeof(plan) / sizeof(plan[0]); ++si) {
                const int vn = plan[si].first, ck = plan[si].second;
                std::vector<uint32_t> batch(size_t(vn), 0u), next(size_t(vn), 0u);
                batch[0] = cur;
                for (int i = 1; i < vn; ++i) batch[size_t(i)] = uint32_t((cur + uint32_t(i * 3 + si)) % V);
                ds.forward_verify(batch.data(), int(pos), vn, next.data(), /*client=*/false);
                ds.commit_verify(ck);
                pos += uint32_t(ck); cur = next[size_t(ck - 1)];
                out.insert(out.end(), next.begin(), next.end());
                if (!disable_graphs && si == 1) {
                    const auto &vg1 = ds.decode_graphs.at(0).verify[1];
                    check(vg1.pre[0] && vg1.pre[1] && vg1.pre[0].key() == Ds41Cuda::kPreGraphKeyValid &&
                              vg1.pre[1].key() == Ds41Cuda::kPreGraphKeyValid,
                          "short-context verify captures lightweight pre[0/1] graphs when mv_hi <= top_k");
                }
            }
            if (!disable_graphs) {
                const auto &vg1 = ds.decode_graphs.at(0).verify[1];
                check(vg1.pre[0] && vg1.pre[1] && (vg1.pre[0].key() & Ds41Cuda::kPreGraphKeyIdxIq) != 0 &&
                          (vg1.pre[1].key() & Ds41Cuda::kPreGraphKeyIdxIq) != 0,
                      "short-context verify recaptures full indexer pre[0/1] graphs across straddling mv_hi > top_k");
            }
            final_logits.resize(size_t(V));
            ds41_check(cudaMemcpy(final_logits.data(), eng->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost),
                       "reading boundary verify logits");
            return out;
        };
        std::vector<float> bv_e, bv_g;
        const auto bvt_e = run_bnd_verify(true, bv_e);
        const auto bvt_g = run_bnd_verify(false, bv_g);
        check(bvt_g == bvt_e && std::memcmp(bv_g.data(), bv_e.data(), size_t(V) * sizeof(float)) == 0,
              "short-context graphed verify matches eager bitwise across straddling mv_hi <= top_k -> mv_hi > top_k");
    }

    // Short context (context < sliding_window -> ring_rows < sliding_window): must cleanly skip TC graphs.
    {
        auto short_cfg = cfg; short_cfg.sliding_window = 256;
        constexpr uint32_t short_ctx = 160;
        check(short_ctx < uint32_t(short_cfg.sliding_window), "short-context fixture has ctx < sliding_window");
        auto eng = make_ds41_engine(g, short_cfg, short_ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        eng->set_ignore_eos(true);
        auto &ds = static_cast<Ds41Cuda &>(*eng);
        ds.spec_begin(prompt, 1, 0);
        (void) ds.step(ds.spec_tokens(0).at(0), uint32_t(prompt.size()), true, nullptr);
        check(!ds.decode_graphs_disabled() && !ds.decode_graphs.at(0).pre[0] && !ds.decode_graphs.at(0).pre[1],
              "short context skips graphs cleanly without capture error");
    }

    // Non-LIFO dual-engine lifetime: destroying engine A before engine B keeps tiled/mt settings intact for B,
    // and destroying B restores globals cleanly.
    {
        const int mt8_0 = tqllm_cuda::get_expert_mt(8), mt11_0 = tqllm_cuda::get_expert_mt(11);
        const bool tiled_0 = tqllm_cuda::is_tiled_experts();
        auto eng_a = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        auto eng_b = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        eng_a.reset();  // non-LIFO: destroy older engine first
        check(tqllm_cuda::get_expert_mt(8) == 2 && tqllm_cuda::get_expert_mt(11) == 2,
              "non-LIFO destruction preserves expert_mt for surviving DS41 engine");
        check(tqllm_cuda::is_tiled_experts(), "non-LIFO destruction preserves tiled_experts for surviving DS41 engine");
        eng_b->set_ignore_eos(true);
        auto &ds_b = static_cast<Ds41Cuda &>(*eng_b);
        ds_b.spec_begin(prompt, 1, 0);
        uint32_t cur = ds_b.spec_tokens(0).at(0);
        std::vector<uint32_t> toks = {cur};
        for (int s = 0; s < 6; ++s) {
            cur = ds_b.step(cur, uint32_t(prompt.size()) + uint32_t(s), true, nullptr);
            toks.push_back(cur);
        }
        check(toks == t_eager, "surviving DS41 engine after non-LIFO peer destruction decodes identically");
        eng_b.reset();
        check(tqllm_cuda::get_expert_mt(8) == mt8_0 && tqllm_cuda::get_expert_mt(11) == mt11_0,
              "destroying final DS41 engine restores expert_mt");
        check(tqllm_cuda::is_tiled_experts() == tiled_0, "destroying final DS41 engine restores tiled_experts");
    }
}

void test_verify_commit_and_suffix_copy(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const uint32_t V = uint32_t(cfg.vocab);
    const uint32_t ctx = std::max<uint32_t>(1024, V * 8 + 128);

    // 1) Direct verify(n) + commit(k) parity vs sequential step() across both even and odd positions
    // (exercises ratio=2 KV compression rollback, Engram history rollback, IQ1_S/IQ2_XXS dedup, and prefix reuse).
    for (int start_parity = 0; start_parity < 2; ++start_parity) {
        const size_t plen = size_t(24 + start_parity);  // 24 (even) and 25 (odd)
        std::vector<uint32_t> prompt(plen);
        for (size_t i = 0; i < plen; ++i) prompt[i] = uint32_t((i * 5 + 3) % V);

        auto ref = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
        ref->prefill_state(prompt, 0);
        std::vector<uint32_t> seq(10);
        uint32_t cur = uint32_t((plen * 7 + 1) % V);
        for (size_t s = 0; s < seq.size(); ++s) {
            seq[s] = cur;
            cur = ref->step(cur, uint32_t(plen + s), true, nullptr);
        }
        const uint32_t ref_after = cur;

        auto eng = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
        eng->prefill_state(prompt, 0);
        // (a) verify(4) with wrong tokens + commit(0) must roll back cleanly (including odd pending_values/gates):
        const uint32_t wrong4[4] = {(seq[0] + 1) % V, (seq[1] + 2) % V, (seq[2] + 3) % V, (seq[3] + 4) % V};
        uint32_t out4[4] = {};
        eng->verify(wrong4, 4, uint32_t(plen), out4);
        eng->commit(0);
        // (b) verify(4) with first 2 tokens matching seq[0..1] + 2 wrong drafts, commit(2):
        const uint32_t partial4[4] = {seq[0], seq[1], (seq[2] + 5) % V, (seq[3] + 6) % V};
        eng->verify(partial4, 4, uint32_t(plen), out4);
        check(out4[0] == seq[1] && out4[1] == seq[2], "verify(4) produces exact next tokens for matching prefix");
        eng->commit(2);
        // (c) verify(4) with all 4 matching seq[2..5], commit(4):
        eng->verify(&seq[2], 4, uint32_t(plen + 2), out4);
        check(out4[0] == seq[3] && out4[1] == seq[4] && out4[2] == seq[5] && out4[3] == seq[6],
              "verify(4) after partial commit(2) matches sequential step() across ratio=2");
        eng->commit(4);
        // (d) Continue with step() for seq[6..9] and verify exact final token:
        uint32_t got_after = 0;
        for (size_t s = 6; s < seq.size(); ++s)
            got_after = eng->step(seq[s], uint32_t(plen + s), true, nullptr);
        check(got_after == ref_after, "step() after verify+commit matches reference token-for-token");

        // (e) Turn-2 prefix reuse after verify+partial commit must match a cold engine:
        std::vector<uint32_t> turn2 = prompt;
        turn2.insert(turn2.end(), seq.begin(), seq.begin() + 6);
        turn2.push_back((seq[6] + 3) % V);
        turn2.push_back((seq[7] + 3) % V);
        const auto reused = eng->generate_spec(turn2, 4, -1, nullptr);
        auto cold = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
        const auto want = cold->generate_spec(turn2, 4, -1, nullptr);
        check(reused == want, "prefix reuse after verify+commit matches cold engine");
    }

    // 2) SuffixCopy ON (drafts=4) vs OFF (drafts=-1) end-to-end parity (greedy and sampled with penalties):
    // Build a prompt containing [A, B, C, D, t, u1, u2, u3, u4] for every t in 0..V-1, ending with [A, B, C, D],
    // so SuffixCopy is guaranteed to find a 5-token match [A, B, C, D, t_0] on the very first decode step.
    const uint32_t A = 1 % V, B = 2 % V, C = 3 % V, D = 4 % V;
    std::vector<uint32_t> rep_prompt;
    rep_prompt.reserve(size_t(V) * 9 + 8);
    for (uint32_t t = 0; t < V; ++t) {
        rep_prompt.push_back(A);
        rep_prompt.push_back(B);
        rep_prompt.push_back(C);
        rep_prompt.push_back(D);
        rep_prompt.push_back(t);
        rep_prompt.push_back((t + 1) % V);
        rep_prompt.push_back((t + 2) % V);
        rep_prompt.push_back((t + 3) % V);
        rep_prompt.push_back((t + 4) % V);
    }
    rep_prompt.push_back(A);
    rep_prompt.push_back(B);
    rep_prompt.push_back(C);
    rep_prompt.push_back(D);

    auto run_suffix_pair = [&](bool sampled) {
        auto off = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        auto on = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        off->set_ignore_eos(true);
        on->set_ignore_eos(true);
        if (sampled) {
            off->set_sampling(0.7f, 0.9f, 16, 12345u, 0.3f);
            off->set_penalties(1.15f, 0.2f);
            on->set_sampling(0.7f, 0.9f, 16, 12345u, 0.3f);
            on->set_penalties(1.15f, 0.2f);
        }
        uint64_t st_off[5] = {}, st_on[5] = {};
        const auto toks_off = off->generate_spec(rep_prompt, 12, -1, st_off);
        const auto toks_on = on->generate_spec(rep_prompt, 12, 4, st_on);
        check(st_off[1] == 0 && st_off[2] == 0, "drafts=-1 disables SuffixCopy cleanly");
        check(st_on[1] >= 2, "SuffixCopy proposed drafts on repeating suffix");
        check(toks_on == toks_off, sampled ? "SuffixCopy sampled+penalties matches baseline token-for-token"
                                           : "SuffixCopy greedy matches baseline token-for-token");
    };
    run_suffix_pair(false);
    run_suffix_pair(true);
}

enum class SynthDsparkLayout { Canonical, Deepseek41Dspark, Deepseek41DflashDraft };

std::string write_synth_dspark_gguf(const std::string &dir, const Ds41Config &cfg,
                                    SynthDsparkLayout layout = SynthDsparkLayout::Canonical,
                                    float conf_bias_val = 0.0f,
                                    bool quant_q2k_q4k_f16 = false) {
    const std::string fname = quant_q2k_q4k_f16                                    ? "/dspark-synth-dflash-q2k.gguf"
                            : (layout == SynthDsparkLayout::Deepseek41Dspark)      ? "/dspark-synth-dspark.gguf"
                            : (layout == SynthDsparkLayout::Deepseek41DflashDraft) ? "/dspark-synth-dflash-draft.gguf"
                                                                                   : "/dspark-synth.gguf";
    const std::string path = dir + fname;
    OaGgufBuilder b;
    constexpr uint32_t L = 2, E = 8, K = 2, R = 32, B = 5, win = 32;
    const uint64_t H = uint64_t(cfg.hidden), F = uint64_t(cfg.ff_exp), D = uint64_t(cfg.head_dim);
    const uint64_t nh = uint64_t(cfg.n_heads), qr = uint64_t(cfg.q_lora_rank);
    const uint64_t og = uint64_t(cfg.o_groups), orank = uint64_t(cfg.o_lora_rank);
    const uint64_t hc = uint64_t(cfg.hc_mult), hc_dim = hc * H, hc_mix = (2 + hc) * hc;
    const uint64_t V = uint64_t(cfg.vocab);
    const std::vector<uint32_t> taps = {uint32_t(std::max(0, cfg.n_layer - 2)), uint32_t(cfg.n_layer - 1)};
    const uint64_t n_taps = uint64_t(taps.size());

    auto emit_common_kv = [&](const std::string & pfx) {
        b.kv_u32(pfx + "block_count", L);
        b.kv_u32(pfx + "embedding_length", uint32_t(H));
        b.kv_u32(pfx + "expert_feed_forward_length", uint32_t(F));
        b.kv_u32(pfx + "attention.head_count", uint32_t(nh));
        b.kv_u32(pfx + "attention.key_length", uint32_t(D));
        b.kv_u32(pfx + "rope.dimension_count", uint32_t(cfg.rope_dim));
        b.kv_u32(pfx + "attention.q_lora_rank", uint32_t(qr));
        b.kv_u32(pfx + "attention.output_group_count", uint32_t(og));
        b.kv_u32(pfx + "attention.output_lora_rank", uint32_t(orank));
        b.kv_u32(pfx + "attention.sliding_window", win);
        b.kv_f32(pfx + "rope.freq_base", cfg.rope_theta);
        b.kv_f32(pfx + "attention.layer_norm_rms_epsilon", cfg.rms_eps);
        b.kv_u32(pfx + "hyper_connection.count", uint32_t(hc));
        b.kv_u32(pfx + "hyper_connection.sinkhorn_iterations", 10);
        b.kv_f32(pfx + "hyper_connection.epsilon", 1e-6f);
        b.kv_u32(pfx + "expert_count", E);
        b.kv_u32(pfx + "expert_used_count", K);
        b.kv_u32(pfx + "expert_shared_count", 1);
    };

    if (layout == SynthDsparkLayout::Canonical) {
        b.kv_str("general.architecture", "dflash");
        emit_common_kv("dflash.");
        b.kv_bool("dflash.hyper_connection.single_pass", true);
        b.kv_u32("dflash.block_size", B);
        b.kv_u32("tokenizer.ggml.mask_token_id", uint32_t(V - 1));
        b.kv_bool("dflash.sample_from_anchor", true);
        b.kv_bool("dflash.has_confidence_head", true);
        b.kv_arr<uint32_t>("dflash.target_layers", 4, taps);
    } else if (layout == SynthDsparkLayout::Deepseek41Dspark) {
        b.kv_str("general.architecture", "deepseek41-dspark");
        b.kv_str("dspark.target_architecture", "deepseek41");
        b.kv_u32("dspark.block_size", B);
        b.kv_u32("dspark.markov_rank", R);
        b.kv_u32("dspark.n_routed_experts", E);
        b.kv_u32("dspark.num_experts_per_tok", K);
        b.kv_u32("dspark.noise_token_id", uint32_t(V - 1));
        b.kv_arr<uint32_t>("dspark.target_layer_ids", 4, taps);
        char jbuf[1024];
        std::snprintf(
            jbuf, sizeof(jbuf),
            "{\"architectures\":[\"DeepseekV41ForCausalLM\"],\"text_config\":{"
            "\"num_nextn_predict_layers\":%u,\"hidden_size\":%llu,\"moe_intermediate_size\":%llu,"
            "\"num_attention_heads\":%llu,\"head_dim\":%llu,\"qk_rope_head_dim\":%d,\"q_lora_rank\":%llu,"
            "\"o_groups\":%llu,\"o_lora_rank\":%llu,\"sliding_window\":%u,\"rope_theta\":%.9g,"
            "\"rms_norm_eps\":%.9g,\"hc_mult\":%llu,\"hc_sinkhorn_iters\":10,\"hc_eps\":1e-6,"
            "\"n_shared_experts\":1,\"routed_scaling_factor\":1.5,\"norm_topk_prob\":true,\"swiglu_limit\":10.0}}",
            L, static_cast<unsigned long long>(H), static_cast<unsigned long long>(F),
            static_cast<unsigned long long>(nh), static_cast<unsigned long long>(D), cfg.rope_dim,
            static_cast<unsigned long long>(qr), static_cast<unsigned long long>(og),
            static_cast<unsigned long long>(orank), win, double(cfg.rope_theta), double(cfg.rms_eps),
            static_cast<unsigned long long>(hc));
        b.kv_str("dspark.source_config", jbuf);
    } else {
        b.kv_str("general.architecture", "deepseek41-dflash-draft");
        emit_common_kv("deepseek41-dflash-draft.");
        b.kv_f32("deepseek41-dflash-draft.swiglu_clamp_exp", 10.0f);
        b.kv_u32("deepseek41-dflash-draft.dflash.block_size", B);
        b.kv_u32("deepseek41-dflash-draft.dflash.mask_token_id", uint32_t(V - 1));
        b.kv_u32("deepseek41-dflash-draft.dflash.dspark.confidence.enabled", 1);
        b.kv_arr<uint32_t>("deepseek41-dflash-draft.dflash.target_layer_ids", 4, taps);
    }

    uint32_t state = 0x12345678u;
    auto next_f = [&]() {
        state = state * 1664525u + 1013904223u;
        return (float(int32_t(state >> 8) - (1 << 23)) / float(1 << 23)) * 0.05f;
    };
    auto add_f32_rand = [&](const std::string &name, std::vector<uint64_t> ne, float bias = 0.0f) {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        std::vector<float> v(static_cast<size_t>(n));
        for (float &x : v) x = bias + next_f();
        b.add_f32(name, std::move(ne), v);
    };
    auto add_f16_rand = [&](const std::string &name, std::vector<uint64_t> ne) {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        std::vector<uint8_t> raw(size_t(n) * 2);
        auto *p = reinterpret_cast<__half *>(raw.data());
        for (uint64_t i = 0; i < n; ++i) p[i] = __float2half(next_f());
        b.add_raw(name, GGML_F16, std::move(ne), std::move(raw));
    };
    auto add_mxfp4_rand = [&](const std::string &name, uint64_t cols, uint64_t rows, uint64_t exps) {
        const uint64_t blocks = (cols / 32) * rows * exps;
        std::vector<uint8_t> raw(size_t(blocks) * 17);
        for (uint64_t bl = 0; bl < blocks; ++bl) {
            uint8_t *dst = raw.data() + size_t(bl) * 17;
            dst[0] = 123;  // 2^-4 scale
            for (int j = 0; j < 16; ++j) {
                state = state * 1664525u + 1013904223u;
                dst[1 + j] = uint8_t((state >> 16) & 0xffu);
            }
        }
        b.add_raw(name, GGML_MXFP4, {cols, rows, exps}, std::move(raw));
    };
    auto add_q2k_rand = [&](const std::string &name, uint64_t cols, uint64_t rows, uint64_t exps) {
        const uint64_t blocks = (cols / 256) * rows * exps;
        std::vector<uint8_t> raw(size_t(blocks) * 84);
        const __half d_h = __float2half(0.002f), m_h = __float2half(0.001f);
        for (uint64_t bl = 0; bl < blocks; ++bl) {
            uint8_t *dst = raw.data() + size_t(bl) * 84;
            for (int j = 0; j < 80; ++j) {
                state = state * 1664525u + 1013904223u;
                dst[j] = uint8_t((state >> 16) & 0xffu);
            }
            std::memcpy(dst + 80, &d_h, 2);
            std::memcpy(dst + 82, &m_h, 2);
        }
        b.add_raw(name, GGML_Q2_K, {cols, rows, exps}, std::move(raw));
    };
    auto add_q4k_rand = [&](const std::string &name, uint64_t cols, uint64_t rows) {
        const uint64_t blocks = (cols / 256) * rows;
        std::vector<uint8_t> raw(size_t(blocks) * 144);
        const __half d_h = __float2half(0.001f), m_h = __float2half(0.0005f);
        for (uint64_t bl = 0; bl < blocks; ++bl) {
            uint8_t *dst = raw.data() + size_t(bl) * 144;
            std::memcpy(dst + 0, &d_h, 2);
            std::memcpy(dst + 2, &m_h, 2);
            for (int j = 4; j < 144; ++j) {
                state = state * 1664525u + 1013904223u;
                dst[j] = uint8_t((state >> 16) & 0xffu);
            }
        }
        b.add_raw(name, GGML_Q4_K, {cols, rows}, std::move(raw));
    };

    const bool is_dspark_arch = (layout == SynthDsparkLayout::Deepseek41Dspark);
    const bool is_dflash_draft = (layout == SynthDsparkLayout::Deepseek41DflashDraft);
    const std::string last_mtp = "mtp." + std::to_string(L - 1) + ".";

    // Use FP16 (or Q4_K for the quantized draft fixture) for fc.weight & attn_kv.weight so ingest_context() row-scaling runs.
    const std::string fc_name = is_dspark_arch ? "mtp.0.main_proj.weight" : (is_dflash_draft ? "dflash.fc.weight" : "fc.weight");
    if (quant_q2k_q4k_f16) add_q4k_rand(fc_name, n_taps * H, H);
    else add_f16_rand(fc_name, {n_taps * H, H});
    add_f32_rand(is_dspark_arch ? "mtp.0.main_norm.weight" : (is_dflash_draft ? "dflash.hidden_norm.weight" : "enc.output_norm.weight"), {H}, 1.0f);
    add_f32_rand(is_dspark_arch ? (last_mtp + "norm.weight") : "output_norm.weight", {H}, 1.0f);
    // Put +4.0f in column 0 of markov_w1, +0.5f in conf_proj[H + 0], and zero-mean weights on conf_proj[0..H-1]
    // so confidences depend genuinely on hidden state, stay unsaturated (~0.88, well inside (0.05, 0.95)) for
    // bias checks, and stay well above survival thresholds (> 0.65).
    {
        std::vector<__nv_bfloat16> bf(size_t(R * V));
        for (uint64_t row = 0; row < V; ++row) {
            bf[row * R + 0] = __float2bfloat16(4.0f);
            for (uint64_t col = 1; col < R; ++col) bf[row * R + col] = __float2bfloat16(next_f());
        }
        if (is_dspark_arch) {
            // Exercise GGML_F32 markov_w1.weight with exact BF16-rounded values for bit-identical parity check.
            std::vector<float> f32(bf.size());
            for (size_t i = 0; i < bf.size(); ++i) f32[i] = __bfloat162float(bf[i]);
            b.add_f32(last_mtp + "markov_head.markov_w1.weight", {R, V}, f32);
        } else {
            std::vector<uint8_t> raw(bf.size() * 2);
            std::memcpy(raw.data(), bf.data(), raw.size());
            b.add_raw(is_dflash_draft ? "dflash.dspark.markov.w1" : "markov_w1.weight", GGML_BF16, {R, V}, std::move(raw));
        }
    }
    add_f16_rand(is_dspark_arch ? (last_mtp + "markov_head.markov_w2.weight")
                                : (is_dflash_draft ? "dflash.dspark.markov.w2" : "markov_w2.weight"),
                 {R, V});
    {
        std::vector<float> cw(size_t(H + R), 0.0f);
        for (uint64_t i = 0; i < H; ++i) cw[size_t(i)] = next_f() * 0.05f;
        cw[size_t(H)] = 0.5f;
        if (is_dflash_draft) {
            std::vector<uint8_t> raw(cw.size() * 2);
            auto *p = reinterpret_cast<__half *>(raw.data());
            for (size_t i = 0; i < cw.size(); ++i) p[i] = __float2half(cw[i]);
            b.add_raw("dflash.dspark.confidence.weight", GGML_F16, {H + R}, std::move(raw));
            if (quant_q2k_q4k_f16) {
                // Exercise GGML_F16 scalar confidence.bias dequantization path as well.
                std::vector<uint8_t> braw(2);
                const __half bh = __float2half(conf_bias_val);
                std::memcpy(braw.data(), &bh, 2);
                b.add_raw("dflash.dspark.confidence.bias", GGML_F16, {1u}, std::move(braw));
            } else {
                b.add_f32("dflash.dspark.confidence.bias", {1u}, {conf_bias_val});
            }
        } else {
            b.add_f32(is_dspark_arch ? (last_mtp + "confidence_head.proj.weight") : "conf_proj.weight", {H + R, 1}, cw);
        }
    }

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = (is_dspark_arch ? "mtp." : "blk.") + std::to_string(l) + ".";
        add_f32_rand(p + "attn_norm.weight", {H}, 1.0f);
        add_f32_rand(p + "ffn_norm.weight", {H}, 1.0f);
        if (quant_q2k_q4k_f16) add_q4k_rand(p + "attn_q_a.weight", H, qr);
        else add_f32_rand(p + "attn_q_a.weight", {H, qr});
        add_f32_rand(p + "attn_q_a_norm.weight", {qr}, 1.0f);
        add_f32_rand(p + "attn_q_b.weight", {qr, nh * D});
        if (quant_q2k_q4k_f16) add_q4k_rand(p + "attn_kv.weight", H, D);
        else add_f16_rand(p + "attn_kv.weight", {H, D});
        add_f32_rand(p + "attn_kv_a_norm.weight", {D}, 1.0f);
        add_f32_rand(p + "attn_sinks.weight", {nh});
        add_f32_rand(p + "attn_output_a.weight", {(nh * D) / og, og * orank});
        add_f32_rand(p + "attn_output_b.weight", {og * orank, H});
        if (quant_q2k_q4k_f16) add_f16_rand(p + "hc_attn_fn.weight", {hc_dim, hc_mix});
        else add_f32_rand(p + "hc_attn_fn.weight", {hc_dim, hc_mix});
        add_f32_rand(p + "hc_attn_base.weight", {hc_mix});
        add_f32_rand(p + "hc_attn_scale.weight", {3}, 0.1f);
        if (quant_q2k_q4k_f16) add_f16_rand(p + "hc_ffn_fn.weight", {hc_dim, hc_mix});
        else add_f32_rand(p + "hc_ffn_fn.weight", {hc_dim, hc_mix});
        add_f32_rand(p + "hc_ffn_base.weight", {hc_mix});
        add_f32_rand(p + "hc_ffn_scale.weight", {3}, 0.1f);
        add_f32_rand(p + "ffn_gate_inp.weight", {H, E});
        add_f32_rand(p + "exp_probs_b.bias", {E});
        if (is_dspark_arch) b.add_f32(p + "exp_probs_b_vl.bias", {E}, std::vector<float>(size_t(E), 0.25f));
        if (quant_q2k_q4k_f16) {
            add_q4k_rand(p + "ffn_gate_shexp.weight", H, F);
            add_q4k_rand(p + "ffn_up_shexp.weight", H, F);
            add_q4k_rand(p + "ffn_down_shexp.weight", F, H);
            add_q2k_rand(p + "ffn_gate_exps.weight", H, F, E);
            add_q2k_rand(p + "ffn_up_exps.weight", H, F, E);
            add_q2k_rand(p + "ffn_down_exps.weight", F, H, E);
        } else {
            add_f32_rand(p + "ffn_gate_shexp.weight", {H, F});
            add_f32_rand(p + "ffn_up_shexp.weight", {H, F});
            add_f32_rand(p + "ffn_down_shexp.weight", {F, H});
            add_mxfp4_rand(p + "ffn_gate_exps.weight", H, F, E);
            add_mxfp4_rand(p + "ffn_up_exps.weight", H, F, E);
            add_mxfp4_rand(p + "ffn_down_exps.weight", F, H, E);
        }
    }
    b.write(path);
    return path;
}

void test_dspark_end_to_end_parity(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    const std::string dir = std::filesystem::path(iq_path).parent_path().string();
    const std::string dspark_path = write_synth_dspark_gguf(dir, cfg);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const uint32_t V = uint32_t(cfg.vocab);
    const uint32_t ctx = 512;

    // Non-repeating prompt so SuffixCopy never fires and every draft comes from DSpark.
    std::vector<uint32_t> prompt(260);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 7 + (i / 11) * 3 + 1) % V);

    // 0) Explicit --draft-max 7 raises step-1 SuffixCopy count above default_suffix_draft (6) cleanly (M1 / Astra #9).
    {
        const uint32_t A = 1 % V, B = 2 % V, C = 3 % V, D = 4 % V;
        std::vector<uint32_t> rep;
        rep.reserve(size_t(V) * 24 + 4);
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t t = 0; t < V; ++t) {
                rep.push_back(A); rep.push_back(B); rep.push_back(C); rep.push_back(D); rep.push_back(t);
                for (uint32_t k = 1; k <= 7; ++k) rep.push_back((t + k) % V);
            }
        }
        rep.push_back(A); rep.push_back(B); rep.push_back(C); rep.push_back(D);
        const uint32_t rep_ctx = std::max<uint32_t>(ctx, uint32_t(rep.size() + 24));
        auto eng = make_ds41_engine(g, cfg, rep_ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true, 0, "");
        eng->set_ignore_eos(true);
        auto step1_drafts = [&](int drafts) {
            eng->spec_abort(0);
            eng->chunked_prefill()->spec_prefill_begin(rep, 12, drafts);
            while (eng->chunked_prefill()->spec_prefill_step()) {}
            (void) eng->spec_advance();
            uint64_t st[5] = {};
            (void) eng->spec_finish(st);
            return st[1];
        };
        const uint64_t step1_def = step1_drafts(0);
        const uint64_t step1_7 = step1_drafts(7);
        check(step1_def == 6 && step1_7 == 7,
              "SuffixCopy step-1 draft count is 6 by default and 7 with explicit --draft-max 7");
        eng->spec_abort(0);
        uint64_t st_off[5] = {}, st_7[5] = {};
        const auto t_off = eng->generate_spec(rep, 12, -1, st_off);
        eng->spec_abort(0);
        const auto t_7 = eng->generate_spec(rep, 12, 7, st_7);
        check(st_7[1] >= 7 && t_7 == t_off, "SuffixCopy --draft-max 7 matches baseline token-for-token");
    }

    // 0b) Direct Ds41Dspark determinism, ring-wrap & rollback invariance (H1b / Astra #10).
    {
        const GgufFile dg = ds41_open_dspark(dspark_path);
        const Ds41DsparkConfig dcfg = ds41_parse_dspark_config(dg, cfg);
        Ds41RowReader embed;
        embed.open(g, "token_embd.weight");
        cudaStream_t st = nullptr;
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("test_dspark: cudaStreamCreateWithFlags failed");
        auto kv_mem = make_cuda_kv_memory(st);
        const auto & head_t = g.tensors.at("output.weight");
        const auto head_raw = g.read(head_t);
        std::vector<float> head_f32(size_t(cfg.vocab) * size_t(cfg.hidden));
        dequantize_host(head_t.type, head_raw.data(), head_f32.data(), head_f32.size());
        void * d_head = nullptr;
        if (cudaMalloc(&d_head, head_f32.size() * sizeof(float)) != cudaSuccess)
            throw std::runtime_error("test_dspark: cudaMalloc lm_head failed");
        if (cudaMemcpy(d_head, head_f32.data(), head_f32.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("test_dspark: cudaMemcpy lm_head failed");
        const Mat lm_head{d_head, GGML_F32, cfg.vocab, cfg.hidden, nullptr, nullptr};

        {
            Ds41Dspark sp(dg, dcfg, cfg, embed, *kv_mem, /*reference_quant=*/true, st);
            const int n_ctx = 20, n_extra = 5, hc = cfg.hc_mult, H = cfg.hidden;
            const int wrap_total = sp.ring_cap() + 24;
            std::vector<float> h_ctx(size_t(wrap_total + n_extra) * size_t(hc) * size_t(H));
            for (size_t i = 0; i < h_ctx.size(); ++i) h_ctx[i] = float(int(i % 29) - 14) * 0.03f;
            void * d_h = nullptr;
            if (cudaMalloc(&d_h, h_ctx.size() * sizeof(float)) != cudaSuccess)
                throw std::runtime_error("test_dspark: cudaMalloc h_ctx failed");
            if (cudaMemcpy(d_h, h_ctx.data(), h_ctx.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("test_dspark: cudaMemcpy h_ctx failed");
            ds41_check(cudaStreamSynchronize(cudaStreamPerThread), "waiting for test_dspark uploads");  // the drafter runs on `st`
            const auto * p_h = static_cast<const float *>(d_h);

            auto feed = [&](int pos, int off, int n) {
                for (int tl : dcfg.target_layers) sp.capture_tap(tl, p_h, nullptr, off, n);
                sp.ingest_context(pos, n);
            };
            const uint32_t anchor = 7u % V;
            feed(0, 0, n_ctx);
            std::vector<float> c_eager, c_cap, c_replay, c_early, c_keep;
            const auto d_cold = sp.draft(anchor, n_ctx, 4, lm_head, &c_eager);      // call 1: eager warm-up
            const auto d_cap = sp.draft(anchor, n_ctx, 4, lm_head, &c_cap);         // call 2: CUDA graph capture
            const auto d_replay = sp.draft(anchor, n_ctx, 4, lm_head, &c_replay);   // call 3: CUDA graph replay
            sp.set_conf_thresh(1.01f);  // force pre-LM-head slot-0 early exit
            const auto d_early = sp.draft(anchor, n_ctx, 4, lm_head, &c_early);
            sp.set_conf_thresh(0.01f);  // admit slot 0, keep full chain
            const auto d_keep = sp.draft(anchor, n_ctx, 4, lm_head, &c_keep);
            sp.set_conf_thresh(0.0f);
            check(d_cold.size() == 4 && d_cap == d_cold && d_replay == d_cold && d_keep == d_cold &&
                  c_cap == c_eager && c_replay == c_eager && c_keep == c_eager &&
                  d_early.empty() && c_early.size() == 1 && c_early[0] == c_eager[0] && c_eager[0] > 0.65f,
                  "Ds41Dspark CUDA graph capture/replay and slot-0 early-exit match eager bit-for-bit");

            // Dynamic graph replay test: changing anchor + advancing pos + new ingested context must match fresh eager.
            feed(n_ctx, n_ctx, 3);
            const uint32_t anchor2 = (anchor + 5u) % V;
            std::vector<float> c_dyn_graph, c_dyn_eager;
            const auto d_dyn_graph = sp.draft(anchor2, n_ctx + 3, 4, lm_head, &c_dyn_graph);
            {
                Ds41Dspark sp_ref(dg, dcfg, cfg, embed, *kv_mem, /*reference_quant=*/true, st);
                for (int tl : dcfg.target_layers) sp_ref.capture_tap(tl, p_h, nullptr, 0, n_ctx + 3);
                sp_ref.ingest_context(0, n_ctx + 3);
                const auto d_dyn_eager = sp_ref.draft(anchor2, n_ctx + 3, 4, lm_head, &c_dyn_eager);  // call 1 = eager
                check(d_dyn_graph == d_dyn_eager && c_dyn_graph == c_dyn_eager,
                      "Ds41Dspark CUDA graph replay with changed anchor/position/context matches eager bit-for-bit");
            }
            sp.rewind(n_ctx);
            // Simulate a rejected verify writing 5 speculative rows at [n_ctx..n_ctx+4], then rewinding to n_ctx.
            feed(n_ctx, n_ctx, n_extra);
            sp.rewind(n_ctx);
            const auto d_rewound = sp.draft(anchor, n_ctx, 4, lm_head);
            // Gap guard: drafting past ctx_pos_ must return empty.
            const auto d_gap = sp.draft(anchor, n_ctx + 3, 4, lm_head);
            // Reset + identical cold prefill must produce identical drafts.
            sp.reset();
            feed(0, 0, n_ctx);
            const auto d_reset = sp.draft(anchor, n_ctx, 4, lm_head);

            check(d_cold.size() == 4 && d_rewound == d_cold && d_reset == d_cold && d_gap.empty(),
                  "Ds41Dspark drafts are deterministic and invariant across verify+rewind rollback");

            // Bulk cuBLAS ingest_context(n=96 > kIngestTile=64) with BOS outlier (> 65504) vs tiled ingest_context().
            {
                const int n_bulk = 96;
                std::vector<float> h_bulk(h_ctx.begin(), h_ctx.begin() + long(size_t(n_bulk) * size_t(hc) * size_t(H)));
                h_bulk[0] = 80000.0f;  // BOS outlier exercising row-scale FP16 overflow guard
                void * d_hb = nullptr;
                if (cudaMalloc(&d_hb, h_bulk.size() * sizeof(float)) != cudaSuccess)
                    throw std::runtime_error("test_dspark: cudaMalloc h_bulk failed");
                if (cudaMemcpy(d_hb, h_bulk.data(), h_bulk.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                    throw std::runtime_error("test_dspark: cudaMemcpy h_bulk failed");
                ds41_check(cudaStreamSynchronize(cudaStreamPerThread), "waiting for test_dspark uploads");
                cublasHandle_t bh = nullptr;
                if (cublasCreate(&bh) != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("test_dspark: cublasCreate failed");
                const size_t n_taps = dcfg.target_layers.size();
                const size_t w_halfs = std::max(size_t(H) * n_taps * size_t(H), size_t(dcfg.head_dim) * size_t(H));
                const size_t x_halfs = size_t(n_bulk) * std::max(n_taps * size_t(H), size_t(H));
                const size_t y_floats = size_t(n_bulk) * size_t(std::max(H, dcfg.head_dim));
                void * dw = nullptr, * dx = nullptr, * dy = nullptr, * dsc = nullptr;
                cudaMalloc(&dw, w_halfs * sizeof(__half));
                cudaMalloc(&dx, x_halfs * sizeof(__half));
                cudaMalloc(&dy, y_floats * sizeof(float));
                cudaMalloc(&dsc, size_t(n_bulk) * sizeof(float));
                Ds41DsparkIngestScratch isc{bh, static_cast<__half *>(dw), w_halfs,
                                            static_cast<__half *>(dx), x_halfs,
                                            static_cast<float *>(dy), y_floats,
                                            static_cast<float *>(dsc), size_t(n_bulk)};
                sp.reset();
                for (int tl : dcfg.target_layers) sp.capture_tap(tl, static_cast<const float *>(d_hb), nullptr, 0, n_bulk);
                sp.ingest_context(0, n_bulk, &isc);
                std::vector<float> cb, ct;
                const auto db = sp.draft(anchor, n_bulk, 4, lm_head, &cb);
                sp.reset();
                for (int tl : dcfg.target_layers) sp.capture_tap(tl, static_cast<const float *>(d_hb), nullptr, 0, n_bulk);
                sp.ingest_context(0, n_bulk, nullptr);
                const auto dt = sp.draft(anchor, n_bulk, 4, lm_head, &ct);
                float max_cdiff = 0.0f;
                for (size_t i = 0; i < std::min(cb.size(), ct.size()); ++i)
                    max_cdiff = std::max(max_cdiff, std::fabs(cb[i] - ct[i]));
                check(db.size() == 4 && db == dt && cb.size() == 4 && ct.size() == 4 &&
                      std::isfinite(max_cdiff) && max_cdiff < 1e-3f,
                      "Ds41Dspark bulk cuBLAS ingest_context (n=96 + BOS outlier) matches tiled ingest_context");
                cublasDestroy(bh);
                cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dsc); cudaFree(d_hb);
            }

            // Wrap past ring_cap() in chunks and test retained rewind vs out-of-retention rewind.
            sp.reset();
            const int chunk_n = std::min(64, sp.ring_cap());
            for (int pos = 0; pos < wrap_total; pos += chunk_n) {
                const int n = std::min(chunk_n, wrap_total - pos);
                feed(pos, pos, n);
            }
            const auto d_wrap = sp.draft(anchor, wrap_total, 4, lm_head);
            feed(wrap_total, wrap_total, n_extra);
            sp.rewind(wrap_total);
            const auto d_wrap_rw = sp.draft(anchor, wrap_total, 4, lm_head);
            // Rewind before retained history (ctx_valid_from_ >= wrap_total + n_extra - ring_cap() > 0):
            // drafting at an evicted position where sliding_window extends before ctx_valid_from_ must return empty.
            const int evicted_pos = wrap_total - sp.ring_cap() + 1;
            sp.rewind(evicted_pos);
            const auto d_evicted = sp.draft(anchor, evicted_pos, 4, lm_head);
            check(d_wrap.size() == 4 && d_wrap_rw == d_wrap && d_evicted.empty(),
                  "Ds41Dspark preserves wrapped-ring rewind invariance and refuses evicted-history drafts");

            // 0c) CPU-offloaded MXFP4 routed experts (MoeCpuPool inside CUDA graph) + bulk cuBLAS ingest_context():
            {
                Ds41Dspark sp_cpu(dg, dcfg, cfg, embed, *kv_mem, /*reference_quant=*/true, st,
                                  /*cpu_offload_experts=*/true);
                check(sp_cpu.cpu_experts_enabled(), "Ds41Dspark enables MoeCpuPool offload on MXFP4 GGUF");
                auto feed_cpu = [&](int pos, int off, int n) {
                    for (int tl : dcfg.target_layers) sp_cpu.capture_tap(tl, p_h, nullptr, off, n);
                    sp_cpu.ingest_context(pos, n);
                };
                feed_cpu(0, 0, n_ctx);
                std::vector<float> cc0, cc1, cc2;
                const auto dc0 = sp_cpu.draft(anchor, n_ctx, 4, lm_head, &cc0);
                const auto dc1 = sp_cpu.draft(anchor, n_ctx, 4, lm_head, &cc1);
                const auto dc2 = sp_cpu.draft(anchor, n_ctx, 4, lm_head, &cc2);
                check(dc0.size() == 4 && dc1 == dc0 && dc2 == dc0 && cc1 == cc0 && cc2 == cc0,
                      "Ds41Dspark CPU-offloaded MXFP4 CUDA graph capture/replay is deterministic");
                // Dynamic CPU-offloaded graph replay with changed anchor + advanced pos + new context vs fresh eager.
                feed_cpu(n_ctx, n_ctx, 3);
                std::vector<float> cc_dyn_g, cc_dyn_e;
                const uint32_t anchor3 = (anchor + 9u) % V;
                const auto dc_dyn_g = sp_cpu.draft(anchor3, n_ctx + 3, 4, lm_head, &cc_dyn_g);
                {
                    Ds41Dspark sp_cpu_ref(dg, dcfg, cfg, embed, *kv_mem, /*reference_quant=*/true, st,
                                          /*cpu_offload_experts=*/true);
                    for (int tl : dcfg.target_layers) sp_cpu_ref.capture_tap(tl, p_h, nullptr, 0, n_ctx + 3);
                    sp_cpu_ref.ingest_context(0, n_ctx + 3);
                    const auto dc_dyn_e = sp_cpu_ref.draft(anchor3, n_ctx + 3, 4, lm_head, &cc_dyn_e);
                    check(dc_dyn_g == dc_dyn_e && cc_dyn_g == cc_dyn_e,
                          "Ds41Dspark CPU-offloaded MXFP4 dynamic graph replay matches eager bit-for-bit");
                }
                sp_cpu.rewind(n_ctx);
                feed_cpu(n_ctx, n_ctx, n_extra);
                sp_cpu.rewind(n_ctx);
                const auto dc_rw = sp_cpu.draft(anchor, n_ctx, 4, lm_head);
                check(dc_rw == dc0, "Ds41Dspark CPU-offloaded MXFP4 preserves verify+rewind invariance");
            }

            // 0d) Community DSpark GGUF layouts (eager + CUDA graph capture + replay):
            //     - deepseek41-dspark (source_config JSON + mtp.* + F32 markov_w1 + exp_probs_b_vl dropped): bit-exact vs canonical
            //     - deepseek41-dflash-draft (1D F16 confidence.weight + non-zero confidence.bias)
            //     - quantized deepseek41-dflash-draft (Q2_K experts + Q4_K dense + F16 hc_*_fn + F16 bias) on GPU and CPU offload
            {
                auto run_layout = [&](SynthDsparkLayout layout, float bias, bool quant_q2k, bool cpu_offload,
                                      std::vector<float> & conf_out, const float * h_src_dev) {
                    const std::string lp = write_synth_dspark_gguf(dir, cfg, layout, bias, quant_q2k);
                    const GgufFile gl = ds41_open_dspark(lp);
                    const Ds41DsparkConfig cl = ds41_parse_dspark_config(gl, cfg);
                    Ds41Dspark sp_l(gl, cl, cfg, embed, *kv_mem, /*reference_quant=*/true, st, cpu_offload);
                    if (cpu_offload) check(sp_l.cpu_experts_enabled(), "quantized DSpark enables MoeCpuPool offload");
                    for (int tl : cl.target_layers) sp_l.capture_tap(tl, h_src_dev, nullptr, 0, n_ctx);
                    sp_l.ingest_context(0, n_ctx);
                    std::vector<float> c0, c1, c2;
                    const auto d0 = sp_l.draft(anchor, n_ctx, 4, lm_head, &c0);  // call 1: eager
                    const auto d1 = sp_l.draft(anchor, n_ctx, 4, lm_head, &c1);  // call 2: graph capture
                    const auto d2 = sp_l.draft(anchor, n_ctx, 4, lm_head, &c2);  // call 3: graph replay
                    check(d0.size() == 4 && d1 == d0 && d2 == d0 && c0.size() == 4 && c1 == c0 && c2 == c0,
                          "community DSpark CUDA graph capture/replay matches eager bit-for-bit");
                    conf_out = std::move(c0);
                    return d0;
                };

                std::vector<float> c_dspark;
                const auto d_dspark = run_layout(SynthDsparkLayout::Deepseek41Dspark, 0.0f, false, false, c_dspark, p_h);
                check(d_dspark == d_cold && c_dspark == c_eager,
                      "deepseek41-dspark (mtp.* + F32 markov_w1) matches canonical dflash bit-for-bit");

                constexpr float kBias = -1.5f;
                std::vector<float> c_draft;
                const auto d_draft = run_layout(SynthDsparkLayout::Deepseek41DflashDraft, kBias, false, false, c_draft, p_h);
                check(d_draft == d_cold && c_draft.size() == c_eager.size(),
                      "deepseek41-dflash-draft produces identical draft tokens to canonical dflash");
                if (c_draft.size() == c_eager.size()) {
                    for (size_t i = 0; i < c_draft.size(); ++i) {
                        const bool unsat_ok = c_eager[i] > 0.05f && c_eager[i] < 0.95f &&
                                              std::fabs(c_draft[i] - c_eager[i]) > 0.1f;
                        if (!unsat_ok)
                            std::fprintf(stderr, "  conf[%zu]: eager=%.6f draft=%.6f\n", i, c_eager[i], c_draft[i]);
                        check(unsat_ok,
                              "confidence reference is unsaturated and bias produces a clear probability shift");
                        const double logit_ref = std::log(double(c_eager[i]) / (1.0 - double(c_eager[i])));
                        const float expected = float(1.0 / (1.0 + std::exp(-(logit_ref + double(kBias)))));
                        check(std::fabs(c_draft[i] - expected) < 2e-3f,
                              "deepseek41-dflash-draft 1D F16 confidence.weight + F32 confidence.bias shifts sigmoid cleanly");
                    }
                }

                // Quantized Q2_K experts + Q4_K dense + F16 hc_*_fn + F16 non-zero bias on GPU (incl. >65504 outlier) & CPU offload.
                std::vector<float> h_out = h_ctx;
                h_out[0] = 80000.0f;  // exercises F16 hc_*_fn row-scale overflow guard as well as fc row-scale
                void * d_ho = nullptr;
                if (cudaMalloc(&d_ho, h_out.size() * sizeof(float)) != cudaSuccess)
                    throw std::runtime_error("test_dspark: cudaMalloc h_out failed");
                if (cudaMemcpy(d_ho, h_out.data(), h_out.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                    throw std::runtime_error("test_dspark: cudaMemcpy h_out failed");
                ds41_check(cudaStreamSynchronize(cudaStreamPerThread), "waiting for test_dspark uploads");
                std::vector<float> c_q2_gpu, c_q2_cpu;
                const auto d_q2_gpu = run_layout(SynthDsparkLayout::Deepseek41DflashDraft, kBias, true, false,
                                                 c_q2_gpu, static_cast<const float *>(d_ho));
                const auto d_q2_cpu = run_layout(SynthDsparkLayout::Deepseek41DflashDraft, kBias, true, true,
                                                 c_q2_cpu, static_cast<const float *>(d_ho));
                for (float v : c_q2_gpu) check(std::isfinite(v) && v >= 0.0f && v <= 1.0f, "Q2_K/Q4_K/F16 GPU conf finite");
                for (float v : c_q2_cpu) check(std::isfinite(v) && v >= 0.0f && v <= 1.0f, "Q2_K/Q4_K/F16 CPU-offload conf finite");
                (void) d_q2_gpu;
                (void) d_q2_cpu;
                cudaFree(d_ho);
            }
            cudaFree(d_h);
        }
        kv_mem.reset();
        cudaFree(d_head);
        cudaStreamDestroy(st);
    }

    // Isolate neural drafts by setting TQLLM_DS41_SUFFIX_DRAFT=0 and passing drafts=0 so spec_suffix_limit == 0.
    struct SuffixOffGuard {
        std::string prev;
        bool had = false;
        SuffixOffGuard() {
            if (const char * p = std::getenv("TQLLM_DS41_SUFFIX_DRAFT")) { had = true; prev = p; }
#ifdef _WIN32
            _putenv_s("TQLLM_DS41_SUFFIX_DRAFT", "0");
#else
            setenv("TQLLM_DS41_SUFFIX_DRAFT", "0", 1);
#endif
        }
        ~SuffixOffGuard() {
#ifdef _WIN32
            _putenv_s("TQLLM_DS41_SUFFIX_DRAFT", had ? prev.c_str() : "");
#else
            if (had) setenv("TQLLM_DS41_SUFFIX_DRAFT", prev.c_str(), 1);
            else unsetenv("TQLLM_DS41_SUFFIX_DRAFT");
#endif
        }
    } suffix_off;

    // 1) 1-GPU DSpark parity (greedy, sampled+penalties, chunked prefill, turn-2 prefix reuse, spec_abort).
    auto run_1gpu = [&](bool sampled) {
        auto off = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true, 0, "");
        auto on = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true, 0, dspark_path);
        off->set_ignore_eos(true);
        on->set_ignore_eos(true);
        if (sampled) {
            off->set_sampling(0.7f, 0.9f, 16, 9876u, 0.25f);
            off->set_penalties(1.15f, 0.2f);
            on->set_sampling(0.7f, 0.9f, 16, 9876u, 0.25f);
            on->set_penalties(1.15f, 0.2f);
        }
        uint64_t st_off[5] = {}, st_on[5] = {};
        const auto toks_off = off->generate_spec(prompt, 10, -1, st_off);
        const auto toks_on = on->generate_spec(prompt, 10, 0, st_on);
        check(st_off[1] == 0 && st_on[1] >= 4, "1-GPU DSpark proposed confirmed neural drafts (SuffixCopy off)");
        check(toks_on == toks_off, sampled ? "1-GPU DSpark sampled+penalties matches baseline token-for-token"
                                           : "1-GPU DSpark greedy matches baseline token-for-token");

        if (!sampled && toks_on.size() >= 6) {
            // Turn-2 prefix reuse after DSpark speculative decode + rollback:
            std::vector<uint32_t> turn2 = prompt;
            turn2.insert(turn2.end(), toks_on.begin(), toks_on.begin() + 5);
            turn2.push_back((toks_on[5] + 2) % V);
            const auto t2_on = on->generate_spec(turn2, 6, 0, nullptr);
            const auto t2_off = off->generate_spec(turn2, 6, -1, nullptr);
            check(t2_on == t2_off, "1-GPU DSpark turn-2 prefix reuse matches baseline");

            // Chunked prefill + spec_abort:
            ds41_set_prefill_window(*on, 128);
            on->spec_abort(0);
            on->chunked_prefill()->spec_prefill_begin(prompt, 10, 0);
            while (on->chunked_prefill()->spec_prefill_step()) {}
            while (on->spec_advance()) {}
            uint64_t st_chunk[5] = {};
            const auto t_chunk = on->spec_finish(st_chunk);
            check(st_chunk[1] >= 4 && t_chunk == toks_off, "1-GPU DSpark chunked prefill matches baseline");
        }
    };
    run_1gpu(false);
    run_1gpu(true);

    // 2) 2-GPU automatic split DSpark parity + mismatched draft_model rejection (when 2+ Ampere+ GPUs are present).
    int devices = 0;
    if (cudaGetDeviceCount(&devices) == cudaSuccess && devices >= 2 && device_caps(1).mma_m16n8) {
        const int port = 10000 + int(os::process_id() % 3000);  // below 32768: Linux gives higher ports to connections
        auto open_split = [&](int id, const std::string &draft, int p, std::vector<uint32_t> split_at = {}) {
            EngineOptions opt;
            opt.split_layers = true;
            opt.tp_world = 2;
            opt.tp_rank = id;
            opt.tp_peer = "127.0.0.1";
            opt.tp_port = p;
            opt.fit = false;
            opt.split_at = std::move(split_at);  // empty: exercises automatic split + clean_cut(min_tap)
            opt.draft_model = draft;
            const auto status = cudaSetDevice(id);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            return std::make_unique<Model>(iq_path, "", ctx, 1, opt);
        };
        auto peer = std::async(std::launch::async, [&] {
            auto m1 = open_split(1, dspark_path, port);
            m1->follow();
        });
        {
            auto m0 = open_split(0, dspark_path, port);
            m0->set_ignore_eos(true);
            uint64_t st_off[5] = {}, st_on[5] = {};
            const auto t_off = m0->generate_spec(prompt, 8, -1, st_off);
            m0->spec_abort(0);
            const auto t_on = m0->generate_spec(prompt, 8, 0, st_on);
            check(st_off[1] == 0 && st_on[1] >= 4, "2-GPU auto-split DSpark proposed confirmed neural drafts (SuffixCopy off)");
            check(t_on == t_off, "2-GPU auto-split DSpark greedy matches baseline token-for-token");
            if (t_on.size() >= 5) {
                std::vector<uint32_t> turn2 = prompt;
                turn2.insert(turn2.end(), t_on.begin(), t_on.begin() + 4);
                turn2.push_back((t_on[4] + 1) % V);
                const auto t2_on = m0->generate_spec(turn2, 6, 0, nullptr);
                m0->spec_abort(0);
                const auto t2_off = m0->generate_spec(turn2, 6, -1, nullptr);
                check(t2_on == t2_off, "2-GPU auto-split DSpark turn-2 prefix reuse matches baseline");
            }
        }
        peer.get();

        // Mismatched draft_model between ranks must be rejected cleanly without deadlock.
        auto mis = [&](int id) {
            try {
                (void) open_split(id, id == 0 ? dspark_path : "", port + 1, {2});
            } catch (const std::invalid_argument &e) {
                return std::string(e.what()).find("same context, fit settings") != std::string::npos;
            }
            return false;
        };
        auto mpeer = std::async(std::launch::async, mis, 1);
        const bool m0_refused = mis(0);
        check(mpeer.get() && m0_refused, "2-GPU split rejects mismatched draft_model before loading");
    }
}

int ds41_cuda_split_verify_test(Model &model, const Ds41Config &cfg) {
    const int before = g_failures;
    const uint32_t V = uint32_t(cfg.vocab);
    const uint32_t A = 1 % V, B = 2 % V, C = 3 % V, D = 4 % V;
    std::vector<uint32_t> rep_p;
    rep_p.reserve(size_t(V) * 7 + 4);
    for (uint32_t t = 0; t < V; ++t) {
        rep_p.push_back(A); rep_p.push_back(B); rep_p.push_back(C); rep_p.push_back(D); rep_p.push_back(t);
        rep_p.push_back((t + 1) % V); rep_p.push_back((t + 2) % V);
    }
    rep_p.push_back(A); rep_p.push_back(B); rep_p.push_back(C); rep_p.push_back(D);
    model.set_ignore_eos(true);
    for (int sm = 0; sm < 2; ++sm) {
        if (sm == 1) {
            model.set_sampling(0.7f, 0.9f, 16, 4242u, 0.25f);
            model.set_penalties(1.1f, 0.15f);
        } else {
            model.set_sampling(0.f, 1.f, 0, 0u, 0.f);
            model.set_penalties(1.f, 0.f);
        }
        uint64_t st_off[5] = {}, st_on[5] = {};
        model.spec_abort(0);
        const auto t_off = model.generate_spec(rep_p, 8, -1, st_off);
        model.spec_abort(0);
        const auto t_on = model.generate_spec(rep_p, 8, 4, st_on);
        check(st_off[1] == 0 && st_on[1] >= 2, "2-GPU SuffixCopy proposes drafts on repeating suffix");
        check(t_on == t_off, sm ? "2-GPU SuffixCopy sampled+penalties matches baseline"
                                : "2-GPU SuffixCopy greedy matches baseline");
    }
    // Direct 2-GPU LockstepEngine verify(4) + commit(0/2) vs sequential forward() at odd position (ratio=2 rollback):
    model.set_sampling(0.f, 1.f, 0, 0u, 0.f);
    model.set_penalties(1.f, 0.f);
    std::vector<uint32_t> vp(25);
    for (size_t i = 0; i < vp.size(); ++i) vp[i] = uint32_t((i * 5 + 1) % V);
    model.prefill_state(vp, 0);
    std::vector<uint32_t> vseq(6);
    uint32_t vc = uint32_t(7 % V);
    for (size_t i = 0; i < vseq.size(); ++i) {
        vseq[i] = vc;
        vc = model.forward(vc, uint32_t(vp.size() + i), true);
    }
    const uint32_t want_end = vc;
    model.prefill_state(vp, 0);
    std::vector<uint32_t> vout;
    const std::vector<uint32_t> bad4 = {(vseq[0] + 1) % V, (vseq[1] + 2) % V, (vseq[2] + 3) % V, (vseq[3] + 4) % V};
    model.verify(bad4, uint32_t(vp.size()), vout);
    model.commit(0);
    const std::vector<uint32_t> first4(vseq.begin(), vseq.begin() + 4);
    model.verify(first4, uint32_t(vp.size()), vout);
    check(vout.size() == 4 && vout[0] == vseq[1] && vout[1] == vseq[2] && vout[2] == vseq[3] && vout[3] == vseq[4],
          "2-GPU lockstep verify(4) after commit(0) matches sequential forward()");
    model.commit(2);
    uint32_t got_end = 0;
    for (size_t i = 2; i < vseq.size(); ++i)
        got_end = model.forward(vseq[i], uint32_t(vp.size() + i), true);
    check(got_end == want_end, "2-GPU forward() after verify+commit(2) matches sequential reference");
    return g_failures - before;
}

int ds41_cuda_serve_tests(const std::string &iq_path) {
    test_chunked_prefill_and_sampling(iq_path);
    test_cuda_borrow_and_cancel(iq_path);
    test_cuda_oa_grouped(std::filesystem::path(iq_path).parent_path().string());
    test_decode_graphs_and_fallback(std::filesystem::path(iq_path).parent_path().string());
    test_verify_commit_and_suffix_copy(iq_path);
    test_dspark_end_to_end_parity(iq_path);
    test_prefill_attn_chunk_and_hoist(iq_path);
    g_failures += ds41_cuda_serve_ext_tests(iq_path);
    g_failures += ds41_cuda_fitq2_tests(iq_path);
    {
        const auto g = gguf_open(iq_path);
        const auto cfg = ds41_parse_config(g);
        const LayerRange range{0, uint32_t(cfg.n_layer)};
        const uint32_t ctx = 256;
        auto fp32_eng = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/false);
        auto fp4_eng = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true);
        const size_t b32 = static_cast<Ds41Cuda &>(*fp32_eng).memory_report().kv_device;
        const size_t b4 = static_cast<Ds41Cuda &>(*fp4_eng).memory_report().kv_device;
        size_t expected_saved = 0;
        const size_t fp32_row = size_t(cfg.head_dim + cfg.indexer_head_dim) * sizeof(float);
        const size_t fp4_row = tqllm_cuda::ds41_fp4_row_bytes(cfg.head_dim, 16) +
                               tqllm_cuda::ds41_fp4_row_bytes(cfg.indexer_head_dim, 32);
        for (int l = 0; l < cfg.n_layer; ++l) {
            if (cfg.is_kv_source(l)) {
                const size_t rows = size_t(std::max(1, int(ctx) / cfg.compress_ratios[l]));
                expected_saved += rows * (fp32_row - fp4_row);
            }
        }
        expected_saved += size_t(cfg.n_layer) * size_t(static_cast<Ds41Cuda &>(*fp4_eng).ring_rows) *
                          size_t(cfg.head_dim) * (sizeof(float) - sizeof(__half));
        check(b4 < b32 && (b32 - b4) == expected_saved, "reference_quant compacts compressed KV and SWA storage");
    }
    return g_failures;
}

std::string ds41_test_write_synth_dspark(const std::string &dir, const Ds41Config &cfg) {
    return write_synth_dspark_gguf(dir, cfg);
}
