// GPU unit test for Gemma 4 decode-graph preservation across sparse MongrelKV requests:
//   normal request -> request with sparse global-only MKKV page -> clear_mongrel_kv -> normal request
// Verifies zero graph invalidations/re-captures, bit-exact parity with eager decode, and
// dynamic device-side d_swa_min_pos_ masking against differing stale SWA KV histories.
// Registered with ctest label "gpu" and SKIP_RETURN_CODE 77 when no CUDA GPU is present.

#include "engine.hpp"
#include "gemma4_arch.hpp"
#include "gemma4_engine.hpp"
#include "gemma4_layout.hpp"
#include "gguf.hpp"
#include "mongrelkv.hpp"
#include "mongrelkv_cache.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace tqllm;

namespace {

int g_failures = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::fprintf(stderr, "  FAIL: %s\n", msg.c_str());
        ++g_failures;
    }
}

bool stream_healthy() {
    return cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess;
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

std::vector<float> det_values(size_t n, uint32_t seed, float amp) {
    std::vector<float> out(n);
    uint32_t s = seed * 0x9e3779b9u + 1u;
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        const float u = static_cast<float>(s & 0xffffu) / 32767.5f - 1.0f;
        out[i] = u * amp;
    }
    return out;
}

std::vector<char> encode_f32(const std::vector<float> & vals) {
    std::vector<char> out(vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<char> encode_bf16(const std::vector<float> & vals) {
    std::vector<char> out(vals.size() * sizeof(uint16_t));
    auto * dst = reinterpret_cast<uint16_t *>(out.data());
    for (size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16_bits(vals[i]);
    return out;
}

struct GgufBuilder {
    struct TensorEntry {
        std::string name;
        std::vector<uint64_t> ne;
        uint32_t type = 0;
        std::vector<char> bytes;
    };

    std::string kv_buf;
    uint64_t n_kv = 0;
    std::vector<TensorEntry> tensors;

    template <class T>
    static void put(std::string & dst, T v) {
        const size_t off = dst.size();
        dst.resize(off + sizeof(T));
        std::memcpy(dst.data() + off, &v, sizeof(T));
    }
    static void put_str(std::string & dst, const std::string & s) {
        put<uint64_t>(dst, s.size());
        dst.append(s);
    }

    void kv_str(const std::string & k, const std::string & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 8u);
        put_str(kv_buf, v);
        ++n_kv;
    }
    void kv_u32(const std::string & k, uint32_t v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 4u);
        put<uint32_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_f32(const std::string & k, float v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 6u);
        put<float>(kv_buf, v);
        ++n_kv;
    }
    void kv_u32s(const std::string & k, const std::vector<uint32_t> & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9u);
        put<uint32_t>(kv_buf, 4u);
        put<uint64_t>(kv_buf, v.size());
        for (uint32_t x : v) put<uint32_t>(kv_buf, x);
        ++n_kv;
    }
    void kv_i32s(const std::string & k, const std::vector<int32_t> & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9u);
        put<uint32_t>(kv_buf, 5u);
        put<uint64_t>(kv_buf, v.size());
        for (int32_t x : v) put<int32_t>(kv_buf, x);
        ++n_kv;
    }
    void kv_strs(const std::string & k, const std::vector<std::string> & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9u);
        put<uint32_t>(kv_buf, 8u);
        put<uint64_t>(kv_buf, v.size());
        for (const auto & x : v) put_str(kv_buf, x);
        ++n_kv;
    }

    void add_minimal_tokenizer(uint32_t vocab) {
        kv_str("tokenizer.ggml.model", "gpt2");
        kv_str("tokenizer.ggml.pre", "qwen35");
        std::vector<std::string> toks;
        std::vector<int32_t> tok_types;
        toks.reserve(vocab);
        tok_types.reserve(vocab);
        for (uint32_t i = 0; i < vocab; ++i) {
            if (i + 1u == vocab) {
                toks.push_back("<|eot|>");
                tok_types.push_back(3);
            } else {
                toks.push_back("t" + std::to_string(i));
                tok_types.push_back(1);
            }
        }
        kv_strs("tokenizer.ggml.tokens", toks);
        kv_i32s("tokenizer.ggml.token_type", tok_types);
        kv_strs("tokenizer.ggml.merges", {});
        kv_u32("tokenizer.ggml.eos_token_id", vocab - 1u);
    }

    void add_tensor(const std::string & name, std::vector<uint64_t> ne, uint32_t type, std::vector<char> bytes) {
        tensors.push_back({name, std::move(ne), type, std::move(bytes)});
    }

    void write(const fs::path & path) const {
        constexpr uint64_t kAlign = 32u;
        std::string hdr = "GGUF";
        put<uint32_t>(hdr, 3u);
        put<uint64_t>(hdr, tensors.size());
        put<uint64_t>(hdr, n_kv);

        std::string tdir;
        uint64_t rel_off = 0;
        for (const auto & t : tensors) {
            put_str(tdir, t.name);
            put<uint32_t>(tdir, static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) put<uint64_t>(tdir, d);
            put<uint32_t>(tdir, t.type);
            put<uint64_t>(tdir, rel_off);
            rel_off += t.bytes.size();
            rel_off = (rel_off + kAlign - 1u) & ~(kAlign - 1u);
        }

        const uint64_t pre_data = hdr.size() + kv_buf.size() + tdir.size();
        const uint64_t pad0 = ((pre_data + kAlign - 1u) & ~(kAlign - 1u)) - pre_data;
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("failed to open " + path.string());
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        out.write(kv_buf.data(), static_cast<std::streamsize>(kv_buf.size()));
        out.write(tdir.data(), static_cast<std::streamsize>(tdir.size()));
        std::vector<char> zeros(kAlign, 0);
        if (pad0 > 0) out.write(zeros.data(), static_cast<std::streamsize>(pad0));
        for (const auto & t : tensors) {
            out.write(t.bytes.data(), static_cast<std::streamsize>(t.bytes.size()));
            const size_t pad = ((t.bytes.size() + kAlign - 1u) & ~(kAlign - 1u)) - t.bytes.size();
            if (pad > 0) out.write(zeros.data(), static_cast<std::streamsize>(pad));
        }
        out.flush();
        if (!out) throw std::runtime_error("failed to write " + path.string());
    }
};

uint64_t numel(const std::vector<uint64_t> & ne) {
    uint64_t n = 1;
    for (uint64_t d : ne) n *= d;
    return n;
}

std::vector<float> read_logits(Engine & e) {
    e.synchronize();
    std::vector<float> lg(e.vocab(), 0.0f);
    if (cudaMemcpy(lg.data(), e.logits(), lg.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("cudaMemcpy logits failed");
    }
    return lg;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

std::vector<uint32_t> run_greedy(Engine & e, const std::vector<uint32_t> & prompt, uint32_t count) {
    e.spec_begin(prompt, count, 0);
    while (e.spec_advance()) {}
    return e.spec_finish(nullptr);
}

GraphStats get_graph_stats(const Engine & eng) {
    GraphStats gs{};
    check(eng.graph_stats(gs), "gemma4 engine must expose GraphStats");
    return gs;
}

void write_synthetic_gemma4_gguf(const fs::path & path) {
    constexpr uint32_t V = 64, H = 64, NH = 4, NKV = 2, HD = 64, FF = 128, PLE = 16, NL = 4;

    GgufBuilder g;
    g.kv_str("general.architecture", "gemma4");
    g.kv_u32("gemma4.block_count", NL);
    g.kv_u32("gemma4.vocab_size", V);
    g.kv_u32("gemma4.embedding_length", H);
    g.kv_u32("gemma4.attention.head_count", NH);
    g.kv_u32("gemma4.attention.head_count_kv", NKV);
    g.kv_u32("gemma4.feed_forward_length", FF);
    g.kv_u32("gemma4.attention.key_length", HD);
    g.kv_u32("gemma4.attention.value_length", HD);
    g.kv_u32("gemma4.attention.key_length_swa", HD);
    g.kv_u32("gemma4.attention.value_length_swa", HD);
    g.kv_u32("gemma4.attention.sliding_window", 64u);
    g.kv_u32s("gemma4.attention.sliding_window_pattern", {1u, 0u, 1u, 0u});
    g.kv_u32("gemma4.attention.shared_kv_layers", 1u);
    g.kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    g.kv_u32("gemma4.embedding_length_per_layer_input", PLE);
    g.kv_f32("gemma4.rope.freq_base", 1000000.0f);
    g.kv_f32("gemma4.rope.freq_base_swa", 10000.0f);
    g.kv_f32("gemma4.final_logit_softcapping", 30.0f);
    g.add_minimal_tokenizer(V);

    Gemma4Hparams hp{};
    hp.n_layer = NL;
    hp.vocab_size = V;
    hp.n_embd = H;
    hp.n_head = NH;
    hp.n_head_kv = NKV;
    hp.n_head_kv_per_layer = {NKV, NKV, NKV, NKV};
    hp.n_ff = FF;
    hp.n_ff_per_layer = {FF, FF, FF, FF};
    hp.n_embd_head_k = HD;
    hp.n_embd_head_v = HD;
    hp.n_embd_head_k_swa = HD;
    hp.n_embd_head_v_swa = HD;
    hp.n_swa = 64u;
    hp.is_swa_layer = {true, false, true, false};
    hp.n_kv_shared_layers = 1u;
    hp.n_layer_kv_from_start = NL - 1u;
    hp.n_embd_per_layer = PLE;

    uint32_t seed = 42u;
    for (const auto & spec : gemma4_expected_tensor_specs(hp, /*fused_moe_gate_up=*/true, /*include_optional=*/true)) {
        if (spec.name == "output.weight") continue;
        const uint64_t n = numel(spec.ne);
        if (spec.ne.size() == 1u) {
            std::vector<float> v(static_cast<size_t>(n), 1.0f);
            if (spec.name != "rope_freqs.weight" && spec.name.find("layer_output_scale") == std::string::npos) {
                auto dv = det_values(static_cast<size_t>(n), seed++, 0.1f);
                for (size_t i = 0; i < v.size(); ++i) v[i] = 1.0f + dv[i];
            }
            g.add_tensor(spec.name, spec.ne, GGML_F32, encode_f32(v));
        } else {
            const float amp = (spec.name == "token_embd.weight") ? 0.35f : (0.18f / std::sqrt(static_cast<float>(spec.ne[0])));
            g.add_tensor(spec.name, spec.ne, GGML_BF16, encode_bf16(det_values(static_cast<size_t>(n), seed++, amp)));
        }
    }
    g.write(path);
}

void run_test(const fs::path & tmp) {
    const fs::path gguf_path = tmp / "gemma4_mk_graphs.gguf";
    write_synthetic_gemma4_gguf(gguf_path);

    auto eng = make_gemma4_engine(gguf_path.string(), gguf_path.string(), 1024u, 1);
    auto ref = make_gemma4_engine(gguf_path.string(), gguf_path.string(), 1024u, 1);
    eng->set_ignore_eos(true);
    eng->set_sampling(0.0f, 1.0f, 0, 1);
    ref->set_ignore_eos(true);
    ref->set_sampling(0.0f, 1.0f, 0, 1);
    check(ref->set_step_graphs(false), "eager reference must allow disabling step graphs");

    auto * eng_mk = eng->mongrel_kv_injector();
    auto * ref_mk = ref->mongrel_kv_injector();
    check(eng_mk != nullptr && ref_mk != nullptr, "gemma4 must expose MongrelKvInjector");
    if (!eng_mk || !ref_mk) return;

    // Export a sparse global-only MKKV page (scope_id=8 generic_global covering global layer 1, skipping SWA 0 & 2).
    const std::vector<uint32_t> doc_prefix = {4u, 9u, 15u, 22u, 31u, 38u, 45u, 52u, 6u, 12u, 18u, 24u};
    std::vector<uint8_t> mkkv_wire;
    MongrelKvExportOptions eopts;
    eopts.quant = MongrelKvQuant::Bf16;
    eopts.global_only = true;
    const std::string eerr = ref_mk->export_mongrel_kv(0, doc_prefix, eopts, mkkv_wire);
    check(eerr.empty() && !mkkv_wire.empty(), "sparse global-only MKKV export failed: " + eerr);
    if (!eerr.empty() || mkkv_wire.empty()) return;

    MongrelKvConfig cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;
    MongrelKvHostCache host_cache;
    MongrelKvLoadRequest lreq;
    lreq.has_inline_page = true;
    lreq.inline_page_bytes = mkkv_wire;
    lreq.tenant_id = "graph-test";
    MongrelKvVerifiedPage verified;
    const auto lerr = load_and_verify_mongrel_kv(cfg, lreq, verified, &host_cache);
    check(lerr.ok() && verified.cache_generation >= 1u,
          "load_and_verify_mongrel_kv failed: " + lerr.message);
    if (!lerr.ok()) return;

    // Phase 1: Normal request (warms up, captures, and replays the bucket-512 decode graph on `eng`).
    const std::vector<uint32_t> p_norm1 = {1u, 7u, 13u, 29u, 42u, 5u, 11u, 19u, 23u, 33u, 37u, 41u};
    const auto out1_eng = run_greedy(*eng, p_norm1, 6u);
    const auto lg1_eng = read_logits(*eng);
    const auto out1_ref = run_greedy(*ref, p_norm1, 6u);
    const auto lg1_ref = read_logits(*ref);
    const float diff1 = max_abs_diff(lg1_eng, lg1_ref);
    check(out1_eng == out1_ref && diff1 == 0.0f,
          "Phase 1 normal request graph vs eager mismatch (diff=" + std::to_string(diff1) + ")");

    const GraphStats gs1 = get_graph_stats(*eng);
    check(gs1.warmups == 1u && gs1.captures == 1u && gs1.replays == 3u && gs1.invalidations == 0u,
          "Phase 1 expected warmups=1 captures=1 replays=3 invalidations=0, got " +
              std::to_string(gs1.warmups) + "/" + std::to_string(gs1.captures) + "/" +
              std::to_string(gs1.replays) + "/" + std::to_string(gs1.invalidations));

    // Capture a clean pre-injection baseline for Phase 3 (14 prompt + 6 decode -> q_pos up to 19 >= swa_skip_hi=12)
    // so Phase 3 catches a dropped d_swa_min_pos_ zeroing even though `eng` and `ref` share the same code.
    const std::vector<uint32_t> p_norm3 = {2u, 8u, 14u, 20u, 26u, 32u, 38u, 44u, 50u, 56u, 6u, 12u, 18u, 24u};
    const auto out3_base = run_greedy(*ref, p_norm3, 6u);
    const auto lg3_base = read_logits(*ref);

    // Pollute `ref`'s SWA KV rows [0..11] with a completely different prompt so Phase 2 proves
    // `d_swa_min_pos_` dynamically masks stale SWA rows [0..11] inside the captured graph.
    const std::vector<uint32_t> p_pollute_ref = {50u, 51u, 52u, 53u, 54u, 55u, 56u, 57u, 58u, 59u, 60u, 61u};
    (void) run_greedy(*ref, p_pollute_ref, 2u);

    // Phase 2: Request with sparse global-only MKKV page (must reuse captured graph without invalidation).
    const MongrelKvGpuCacheStats st0 = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st0.hits == 0u && st0.misses == 0u && st0.entries == 0u && st0.bytes == 0u,
          "Phase 2 expected empty initial GPU cache stats");
    const std::vector<uint32_t> p_suffix = {3u, 17u, 25u, 39u};

    // Phase 2a: Page with cache_generation == 0 must skip both GPU cache lookup and insert.
    {
        MongrelKvVerifiedPage gen0 = verified;
        gen0.cache_generation = 0u;
        check(eng_mk->inject_mongrel_kv(0, gen0).empty(), "Phase 2a gen0 inject 1 failed");
        check(ref_mk->inject_mongrel_kv(0, gen0).empty(), "Phase 2a ref gen0 inject failed");
        const auto out_g0_1 = run_greedy(*eng, p_suffix, 6u);
        const auto lg_g0_1 = read_logits(*eng);
        const auto out_g0_ref = run_greedy(*ref, p_suffix, 6u);
        const auto lg_g0_ref = read_logits(*ref);
        check(out_g0_1 == out_g0_ref && max_abs_diff(lg_g0_1, lg_g0_ref) == 0.0f,
              "Phase 2a gen0 graph vs eager mismatch");
        eng_mk->clear_mongrel_kv(0);
        ref_mk->clear_mongrel_kv(0);

        check(eng_mk->inject_mongrel_kv(0, gen0).empty(), "Phase 2a gen0 inject 2 failed");
        const auto out_g0_2 = run_greedy(*eng, p_suffix, 6u);
        check(out_g0_2 == out_g0_ref, "Phase 2a gen0 repeat output mismatch");
        eng_mk->clear_mongrel_kv(0);

        const auto st_g0 = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_g0.hits == 0u && st_g0.misses == 0u && st_g0.entries == 0u &&
              st_g0.bytes == 0u && st_g0.evictions == 0u,
              "Phase 2a cache_generation == 0 must neither look up nor populate GPU cache");
    }

    const std::string inj_eng = eng_mk->inject_mongrel_kv(0, verified);
    const std::string inj_ref = ref_mk->inject_mongrel_kv(0, verified);
    check(inj_eng.empty() && inj_ref.empty(), "Phase 2 inject failed: " + inj_eng + " / " + inj_ref);
    const MongrelKvGpuCacheStats st2 = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st2.misses == 1u && st2.hits == 0u && st2.entries == 1u && st2.bytes > 0u,
          "Phase 2 cold inject must record miss=1, hit=0, entries=1, bytes>0");
    const size_t single_entry_bytes = st2.bytes;

    const auto out2_eng = run_greedy(*eng, p_suffix, 6u);
    const auto lg2_eng = read_logits(*eng);
    const auto out2_ref = run_greedy(*ref, p_suffix, 6u);
    const auto lg2_ref = read_logits(*ref);
    const float diff2 = max_abs_diff(lg2_eng, lg2_ref);
    check(out2_eng == out2_ref && diff2 == 0.0f,
          "Phase 2 sparse MKKV graph vs eager mismatch (diff=" + std::to_string(diff2) + ")");

    const GraphStats gs2 = get_graph_stats(*eng);
    check(gs2.captures == gs1.captures && gs2.invalidations == 0u && gs2.replays == gs1.replays + 15u,
          "Phase 2 sparse MKKV must preserve captured graph (expected captures=1 inv=0 replays=" +
              std::to_string(gs1.replays + 15u) + ", got " + std::to_string(gs2.captures) + "/" +
              std::to_string(gs2.invalidations) + "/" + std::to_string(gs2.replays) + ")");

    // Phase 3: clear_mongrel_kv -> normal request crossing q_pos >= swa_skip_hi (12) in both prefill
    // and decode, proving d_swa_min_pos_ was reset to 0 while preserving the captured graph.
    eng_mk->clear_mongrel_kv(0);
    ref_mk->clear_mongrel_kv(0);

    const auto out3_eng = run_greedy(*eng, p_norm3, 6u);
    const auto lg3_eng = read_logits(*eng);
    const auto out3_ref = run_greedy(*ref, p_norm3, 6u);
    const auto lg3_ref = read_logits(*ref);
    const float diff3_base = max_abs_diff(lg3_eng, lg3_base);
    const float diff3_ref_base = max_abs_diff(lg3_ref, lg3_base);
    const float diff3 = max_abs_diff(lg3_eng, lg3_ref);
    check(out3_eng == out3_base && diff3_base == 0.0f,
          "Phase 3 post-clear normal request graph vs pre-injection baseline mismatch (diff=" +
              std::to_string(diff3_base) + ")");
    check(out3_ref == out3_base && diff3_ref_base == 0.0f,
          "Phase 3 post-clear normal request eager vs pre-injection baseline mismatch (diff=" +
              std::to_string(diff3_ref_base) + ")");
    check(out3_eng == out3_ref && diff3 == 0.0f,
          "Phase 3 post-clear normal request graph vs eager mismatch (diff=" + std::to_string(diff3) + ")");

    const GraphStats gs3 = get_graph_stats(*eng);
    check(gs3.captures == gs1.captures && gs3.invalidations == 0u && gs3.replays == gs2.replays + 5u,
          "Phase 3 post-clear normal request must preserve captured graph (expected captures=1 inv=0 replays=" +
              std::to_string(gs2.replays + 5u) + ", got " + std::to_string(gs3.captures) + "/" +
              std::to_string(gs3.invalidations) + "/" + std::to_string(gs3.replays) + ")");

    // Phase 4: Re-inject same sparse MKKV page (hits GPU hydrated cache fast path) and verify identical
    // output and preserved decode graphs.
    const std::string inj4_eng = eng_mk->inject_mongrel_kv(0, verified);
    check(inj4_eng.empty(), "Phase 4 cached re-inject failed: " + inj4_eng);
    const MongrelKvGpuCacheStats st4 = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st4.hits == 1u && st4.misses == 1u && st4.entries == 1u && st4.bytes == single_entry_bytes,
          "Phase 4 re-inject must hit warm GPU cache (hits=1, misses=1, entries=1)");
    const auto out4_eng = run_greedy(*eng, p_suffix, 6u);
    const auto lg4_eng = read_logits(*eng);
    const float diff4 = max_abs_diff(lg4_eng, lg2_ref);
    check(out4_eng == out2_ref && diff4 == 0.0f,
          "Phase 4 cached sparse MKKV mismatch (diff=" + std::to_string(diff4) + ")");
    const GraphStats gs4 = get_graph_stats(*eng);
    check(gs4.captures == gs1.captures && gs4.invalidations == 0u && gs4.replays == gs3.replays + 5u,
          "Phase 4 cached sparse MKKV must preserve captured graph");
    eng_mk->clear_mongrel_kv(0);

    // Phase 4b: cache_generation == 0 with a resident gen>=1 entry must neither hit nor evict it.
    {
        MongrelKvVerifiedPage gen0 = verified;
        gen0.cache_generation = 0u;
        check(eng_mk->inject_mongrel_kv(0, gen0).empty(), "Phase 4b gen0 inject with warm cache failed");
        const auto out4b = run_greedy(*eng, p_suffix, 6u);
        check(out4b == out2_ref, "Phase 4b gen0 parity mismatch");
        eng_mk->clear_mongrel_kv(0);
        const auto st4b = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st4b.hits == st4.hits && st4b.misses == st4.misses &&
              st4b.entries == st4.entries && st4b.bytes == st4.bytes && st4b.evictions == st4.evictions,
              "Phase 4b gen0 inject must leave resident gen>=1 GPU cache untouched and never hit");
    }

    // Phase 5a: Tampered page on a warm GPU cache hit must fail closed before mutating GPU state.
    MongrelKvVerifiedPage tampered = verified;
    if (tampered.page_bytes.empty() && tampered.shared_page_bytes) {
        tampered.page_bytes = *tampered.shared_page_bytes;
    }
    tampered.shared_page_bytes.reset();
    tampered.immutable_verified = false;
    check(!tampered.page_bytes.empty(), "Phase 5a expected page bytes for tamper probe");
    if (!tampered.page_bytes.empty()) {
        tampered.page_bytes.back() ^= 0x5Au;
        const std::string terr = eng_mk->inject_mongrel_kv(0, tampered);
        check(!terr.empty() && terr.find("mongrel_kv_security_error") != std::string::npos,
              "Phase 5a tampered GPU cache hit must return mongrel_kv_security_error, got: " + terr);
        const MongrelKvGpuCacheStats st5a = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st5a.hits == st4.hits && st5a.misses == st4.misses,
              "Phase 5a tampered hit must not increment hits or misses");
        const auto out5a = run_greedy(*eng, p_norm3, 6u);
        const auto lg5a = read_logits(*eng);
        check(out5a == out3_base && max_abs_diff(lg5a, lg3_base) == 0.0f,
              "Phase 5a failed tamper rejection must leave live GPU state untouched");
    }

    // Phase 5b: Host-cache generation invalidation must evict stale GPU cache entries and re-hydrate cleanly.
    MongrelKvVerifiedPage gen_bumped = verified;
    gen_bumped.cache_generation = verified.cache_generation + 1u;
    const std::string inj5b = eng_mk->inject_mongrel_kv(0, gen_bumped);
    check(inj5b.empty(), "Phase 5b generation-bumped inject failed: " + inj5b);
    const MongrelKvGpuCacheStats st5b = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st5b.evictions == st4.evictions + 1u && st5b.misses == st4.misses + 1u &&
          st5b.hits == st4.hits && st5b.entries == 1u,
          "Phase 5b generation bump must evict stale entry and record cache miss");
    const auto out5b = run_greedy(*eng, p_suffix, 6u);
    const auto lg5b = read_logits(*eng);
    check(out5b == out2_ref && max_abs_diff(lg5b, lg2_ref) == 0.0f,
          "Phase 5b generation-bumped parity mismatch");
    eng_mk->clear_mongrel_kv(0);

    // Phase 5c: Bounded LRU eviction past kMongrelKvGpuCacheMaxEntries (8) preserves exactness and CUDA health.
    const size_t n_evict_pages = kMongrelKvGpuCacheMaxEntries + 2u;
    std::vector<MongrelKvVerifiedPage> extra_pages;
    extra_pages.reserve(n_evict_pages);
    for (size_t i = 0; i < n_evict_pages; ++i) {
        std::vector<uint32_t> doc = doc_prefix;
        doc[0] = static_cast<uint32_t>((doc[0] + i + 1u) % 60u);
        std::vector<uint8_t> wire;
        const std::string xe = ref_mk->export_mongrel_kv(0, doc, eopts, wire);
        check(xe.empty() && !wire.empty(), "Phase 5c export failed for page " + std::to_string(i));
        MongrelKvLoadRequest xreq;
        xreq.has_inline_page = true;
        xreq.inline_page_bytes = wire;
        xreq.tenant_id = "graph-evict-" + std::to_string(i);
        MongrelKvVerifiedPage xp;
        const auto xl = load_and_verify_mongrel_kv(cfg, xreq, xp);
        check(xl.ok(), "Phase 5c load_and_verify failed for page " + std::to_string(i));
        xp.cache_generation = gen_bumped.cache_generation;
        const std::string xi = eng_mk->inject_mongrel_kv(0, xp);
        check(xi.empty(), "Phase 5c inject failed for page " + std::to_string(i) + ": " + xi);
        eng_mk->clear_mongrel_kv(0);
        extra_pages.push_back(std::move(xp));
    }
    const MongrelKvGpuCacheStats st5c = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st5c.entries == kMongrelKvGpuCacheMaxEntries &&
          st5c.bytes == kMongrelKvGpuCacheMaxEntries * single_entry_bytes &&
          st5c.evictions == st5b.evictions + 3u && st5c.misses == st5b.misses + n_evict_pages,
          "Phase 5c expected 8 resident entries and 3 LRU evictions across 1+10 distinct pages");

    // Re-inject evicted oldest page (miss + re-populate) and hot newest page (cache hit), verifying stats & parity.
    {
        const auto st_before_miss = eng_mk->mongrel_kv_gpu_cache_stats();
        check(eng_mk->inject_mongrel_kv(0, extra_pages[0]).empty(), "Phase 5c re-inject evicted page 0 failed");
        const auto st_after_miss = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_after_miss.misses == st_before_miss.misses + 1u &&
              st_after_miss.hits == st_before_miss.hits &&
              st_after_miss.evictions == st_before_miss.evictions + 1u,
              "Phase 5c oldest evicted page must miss and trigger one LRU eviction");
        check(ref_mk->inject_mongrel_kv(0, extra_pages[0]).empty(), "Phase 5c ref inject page 0 failed");
        const auto oe = run_greedy(*eng, p_suffix, 4u);
        const auto le = read_logits(*eng);
        const auto orf = run_greedy(*ref, p_suffix, 4u);
        const auto lrf = read_logits(*ref);
        check(oe == orf && max_abs_diff(le, lrf) == 0.0f, "Phase 5c post-eviction parity mismatch for page 0");
        eng_mk->clear_mongrel_kv(0);
        ref_mk->clear_mongrel_kv(0);

        const auto st_before_hit = eng_mk->mongrel_kv_gpu_cache_stats();
        check(eng_mk->inject_mongrel_kv(0, extra_pages.back()).empty(), "Phase 5c re-inject hot page failed");
        const auto st_after_hit = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_after_hit.hits == st_before_hit.hits + 1u && st_after_hit.misses == st_before_hit.misses,
              "Phase 5c newest resident page must hit GPU cache");
        check(ref_mk->inject_mongrel_kv(0, extra_pages.back()).empty(), "Phase 5c ref inject hot page failed");
        const auto oe2 = run_greedy(*eng, p_suffix, 4u);
        const auto le2 = read_logits(*eng);
        const auto orf2 = run_greedy(*ref, p_suffix, 4u);
        const auto lrf2 = read_logits(*ref);
        check(oe2 == orf2 && max_abs_diff(le2, lrf2) == 0.0f, "Phase 5c hot page parity mismatch");
        eng_mk->clear_mongrel_kv(0);
        ref_mk->clear_mongrel_kv(0);
    }

    // Phase 5d: Byte-cap enforcement (evict down to 2 entries, then reject oversized page).
    {
        MongrelKvGpuCacheLimits blim{};
        blim.max_entries = kMongrelKvGpuCacheMaxEntries;
        blim.max_bytes = 2u * single_entry_bytes;
        blim.min_free_bytes = 0u;
        eng_mk->set_mongrel_kv_gpu_cache_limits(blim);
        const auto st_cap = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_cap.entries == 2u && st_cap.bytes == 2u * single_entry_bytes,
              "Phase 5d lowering max_bytes must trim resident cache to 2 entries");
        check(eng_mk->inject_mongrel_kv(0, extra_pages[3]).empty(), "Phase 5d byte-capped inject failed");
        eng_mk->clear_mongrel_kv(0);
        const auto st_cap2 = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_cap2.entries == 2u && st_cap2.bytes <= blim.max_bytes &&
              st_cap2.evictions == st_cap.evictions + 1u,
              "Phase 5d byte-cap insert must evict to stay <= max_bytes");

        blim.max_bytes = single_entry_bytes > 1u ? (single_entry_bytes - 1u) : 0u;
        eng_mk->set_mongrel_kv_gpu_cache_limits(blim);
        check(eng_mk->inject_mongrel_kv(0, extra_pages[4]).empty(), "Phase 5d oversized-page inject failed");
        eng_mk->clear_mongrel_kv(0);
        const auto st_over = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_over.entries == 0u && st_over.bytes == 0u,
              "Phase 5d page exceeding max_bytes must not enter GPU cache");
    }

    // Phase 5e: Headroom-guard refusal (min_free_bytes above device free VRAM skips population).
    {
        MongrelKvGpuCacheLimits hlim{};
        hlim.max_entries = kMongrelKvGpuCacheMaxEntries;
        hlim.max_bytes = kMongrelKvGpuCacheMaxBytes;
        hlim.min_free_bytes = std::numeric_limits<size_t>::max() / 2u;
        eng_mk->set_mongrel_kv_gpu_cache_limits(hlim);
        const auto st_pre = eng_mk->mongrel_kv_gpu_cache_stats();
        check(eng_mk->inject_mongrel_kv(0, extra_pages[5]).empty(), "Phase 5e headroom-skipped inject failed");
        eng_mk->clear_mongrel_kv(0);
        const auto st_post = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_post.entries == 0u && st_post.bytes == 0u &&
              st_post.headroom_skips == st_pre.headroom_skips + 1u,
              "Phase 5e headroom guard must refuse population and increment headroom_skips");
    }

    // Phase 5f: Hit-failure eviction + fallback (fault=2) and F2 device rollback scrubbing (fault=1).
    {
        eng_mk->set_mongrel_kv_gpu_cache_limits(MongrelKvGpuCacheLimits{});
        check(eng_mk->inject_mongrel_kv(0, gen_bumped).empty(), "Phase 5f warm-up inject failed");
        eng_mk->clear_mongrel_kv(0);
        const auto st_warm = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_warm.entries == 1u, "Phase 5f expected 1 warm entry before hit-fault probe");

        eng_mk->inject_mongrel_kv_test_fault(2);
        check(eng_mk->inject_mongrel_kv(0, gen_bumped).empty(),
              "Phase 5f hit-failure fallback must succeed via normal miss hydration");
        const auto st_fb = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_fb.hit_fallbacks == st_warm.hit_fallbacks + 1u &&
              st_fb.evictions >= st_warm.evictions + 1u &&
              st_fb.misses == st_warm.misses + 1u &&
              st_fb.rollbacks == st_warm.rollbacks + 1u,
              "Phase 5f hit fault must record hit_fallback, eviction, rollback, and miss fallback");
        const auto out_fb = run_greedy(*eng, p_suffix, 6u);
        const auto lg_fb = read_logits(*eng);
        check(out_fb == out2_ref && max_abs_diff(lg_fb, lg2_ref) == 0.0f,
              "Phase 5f hit-failure fallback parity mismatch");
        eng_mk->clear_mongrel_kv(0);

        // Cold-miss upload fault (fault=1): must scrub touched KV & d_swa_min_pos_, disarm mk_guard_, and return error.
        const auto st_rb0 = eng_mk->mongrel_kv_gpu_cache_stats();
        eng_mk->inject_mongrel_kv_test_fault(1);
        const std::string rberr = eng_mk->inject_mongrel_kv(0, extra_pages[6]);
        check(!rberr.empty() && rberr.find("mongrel_kv_io_error") != std::string::npos,
              "Phase 5f upload fault must return mongrel_kv_io_error, got: " + rberr);
        const auto st_rb1 = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_rb1.rollbacks == st_rb0.rollbacks + 1u,
              "Phase 5f upload fault must increment rollbacks");
        const auto out_post_rb = run_greedy(*eng, p_norm3, 6u);
        const auto lg_post_rb = read_logits(*eng);
        check(out_post_rb == out3_base && max_abs_diff(lg_post_rb, lg3_base) == 0.0f,
              "Phase 5f post-rollback normal request must match clean baseline bit-for-bit");
    }

    const GraphStats gs5 = get_graph_stats(*eng);
    check(gs5.captures == gs1.captures && gs5.invalidations == 0u,
          "Phase 5 must never invalidate captured decode graphs");

    // Eager reference stayed strictly non-graph throughout all phases.
    const GraphStats gs_ref = get_graph_stats(*ref);
    check(gs_ref.captures == 0u && gs_ref.replays == 0u && gs_ref.invalidations == 0u,
          "eager reference must never capture or replay graphs");
    check(stream_healthy(), "CUDA device healthy after Gemma 4 MongrelKV graph preservation test");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::puts("gemma4-mongrelkv-graphs: skipped (no CUDA device)");
        return 77;
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp = fs::temp_directory_path() / ("tqllm_gemma4_mk_graphs_" + std::to_string(stamp));
    fs::create_directories(tmp);
    struct Cleaner {
        fs::path p;
        ~Cleaner() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleaner{tmp};

    try {
        run_test(tmp);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "  FAIL: exception: %s\n", e.what());
        ++g_failures;
    }
    if (g_failures) return 1;
    std::puts("gemma4-mongrelkv-graphs: ok");
    return 0;
}
