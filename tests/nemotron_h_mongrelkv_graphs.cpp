// GPU unit test for Nemotron-H MongrelKV (CHSP) GPU hydrated cache, F2 device rollback scrubbing,
// and decode CUDA graph preservation across inject_mongrel_kv / clear_mongrel_kv:
//   normal -> cold CHSP inject -> clear_mongrel_kv -> normal -> warm cached CHSP inject ->
//   tamper rejection -> generation invalidation -> LRU & byte-cap eviction -> headroom guard ->
//   hit-failure eviction/fallback -> F2 upload rollback scrubbing.
// Registered with ctest label "gpu" and SKIP_RETURN_CODE 77 when no CUDA GPU is present.

#include "engine.hpp"
#include "gguf.hpp"
#include "mongrelkv.hpp"
#include "mongrelkv_cache.hpp"
#include "nemotron_h_arch.hpp"
#include "nemotron_h_engine.hpp"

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
    check(eng.graph_stats(gs), "nemotron_h engine must expose GraphStats");
    return gs;
}

// Build a synthetic dense Nemotron-H GGUF ("M-A-" = 1 Mamba-2, 1 DenseMlp, 1 NoPE GQA Attention, 1 DenseMlp).
NemotronHHparams write_synthetic_nemotron_h_gguf(const fs::path & path) {
    constexpr uint32_t V = 64, H = 64, NL = 4, FF = 128;
    constexpr uint32_t NH = 2, NKV = 1, HD = 128;
    constexpr uint32_t D_CONV = 4, D_INNER = 128, D_STATE = 64, SSM_NH = 2, SSM_NG = 1;

    GgufBuilder g;
    g.kv_str("general.architecture", "nemotron_h");
    g.kv_u32("nemotron_h.block_count", NL);
    g.kv_u32("nemotron_h.vocab_size", V);
    g.kv_u32("nemotron_h.context_length", 1024u);
    g.kv_u32("nemotron_h.embedding_length", H);
    g.kv_u32("nemotron_h.attention.key_length", HD);
    g.kv_u32("nemotron_h.attention.value_length", HD);
    g.kv_f32("nemotron_h.attention.layer_norm_rms_epsilon", 1e-5f);
    g.kv_u32s("nemotron_h.attention.head_count", {0u, 0u, NH, 0u});
    g.kv_u32s("nemotron_h.attention.head_count_kv", {0u, 0u, NKV, 0u});
    g.kv_u32s("nemotron_h.feed_forward_length", {0u, FF, 0u, FF});
    g.kv_u32("nemotron_h.ssm.conv_kernel", D_CONV);
    g.kv_u32("nemotron_h.ssm.inner_size", D_INNER);
    g.kv_u32("nemotron_h.ssm.state_size", D_STATE);
    g.kv_u32("nemotron_h.ssm.time_step_rank", SSM_NH);
    g.kv_u32("nemotron_h.ssm.group_count", SSM_NG);
    g.add_minimal_tokenizer(V);

    NemotronHHparams hp{};
    hp.arch = "nemotron_h";
    hp.n_layer_all = NL;
    hp.n_layer_trunk = NL;
    hp.vocab_size = V;
    hp.context_length = 1024u;
    hp.n_embd = H;
    hp.n_embd_head_k = HD;
    hp.n_embd_head_v = HD;
    hp.n_head = {0u, 0u, NH, 0u};
    hp.n_head_kv = {0u, 0u, NKV, 0u};
    hp.n_ff = {0u, FF, 0u, FF};
    hp.ssm_d_conv = D_CONV;
    hp.ssm_d_inner = D_INNER;
    hp.ssm_d_state = D_STATE;
    hp.ssm_n_head = SSM_NH;
    hp.ssm_head_dim = D_INNER / SSM_NH;
    hp.ssm_n_group = SSM_NG;
    hp.n_mamba_layers = 1u;
    hp.n_attn_layers = 1u;
    hp.n_mlp_layers = 2u;
    hp.layer_types = {
        NemotronHLayerType::Mamba2,
        NemotronHLayerType::DenseMlp,
        NemotronHLayerType::Attention,
        NemotronHLayerType::DenseMlp,
    };

    uint32_t seed = 101u;
    for (const auto & spec : nemotron_h_tensor_inventory(hp, /*include_mtp=*/false)) {
        const uint64_t n = numel(spec.ne);
        const bool is_f32 = spec.ne.size() == 1u || spec.name.find("ssm_conv1d.weight") != std::string::npos;
        if (is_f32) {
            std::vector<float> vals(static_cast<size_t>(n), 1.0f);
            if (spec.name.find("ssm_a") != std::string::npos) {
                vals.assign(static_cast<size_t>(n), -0.5f);
            } else if (spec.name.find("ssm_dt.bias") != std::string::npos ||
                       spec.name.find("ssm_conv1d") != std::string::npos) {
                vals = det_values(static_cast<size_t>(n), seed++, 0.1f);
            } else {
                auto dv = det_values(static_cast<size_t>(n), seed++, 0.08f);
                for (size_t i = 0; i < vals.size(); ++i) vals[i] = 1.0f + dv[i];
            }
            g.add_tensor(spec.name, spec.ne, GGML_F32, encode_f32(vals));
        } else {
            const float amp = (spec.name == "token_embd.weight" || spec.name == "output.weight")
                ? 0.28f
                : (0.16f / std::sqrt(static_cast<float>(spec.ne[0])));
            g.add_tensor(spec.name, spec.ne, GGML_BF16, encode_bf16(det_values(static_cast<size_t>(n), seed++, amp)));
        }
    }
    g.write(path);
    return hp;
}

MongrelKvVerifiedPage make_verified_chsp(
    const NemotronHHparams & hp,
    uint32_t context,
    uint32_t n_pos,
    uint32_t seed,
    const std::string & tenant_id,
    uint64_t generation = 0u) {
    const ChspTargetContract cc = nemotron_h_build_chsp_contract(hp, context);
    ChspHydrationPlan plan;
    plan.n_pos = n_pos;
    plan.tmax = context;
    plan.rope_dim = 0u;
    plan.last_hidden = det_values(hp.n_embd, seed + 1u, 0.2f);

    const size_t conv_n = size_t(hp.ssm_d_conv - 1u) * size_t(hp.ssm_conv_channels());
    const size_t ssm_n = size_t(hp.ssm_n_head) * size_t(hp.ssm_head_dim) * size_t(hp.ssm_d_state);
    ChspStagedMambaLayer ml;
    ml.mamba_idx = 0u;
    ml.conv_state = det_values(conv_n, seed + 2u, 0.25f);
    ml.ssm_state = det_values(ssm_n, seed + 3u, 0.2f);
    plan.mamba_layers.push_back(std::move(ml));

    ChspStagedAttnLayer al;
    al.attn_idx = 0u;
    const size_t kv_n = size_t(n_pos) * size_t(cc.attn_kv_heads) * size_t(cc.attn_head_dim);
    al.k_f32 = det_values(kv_n, seed + 4u, 0.3f);
    al.v_f32 = det_values(kv_n, seed + 5u, 0.3f);
    plan.attn_layers.push_back(std::move(al));

    std::vector<uint8_t> wire;
    const auto enc = encode_chsp_page(
        plan, cc, hp.n_embd, /*n_heads=*/2u, hp.ssm_n_group, hp.ssm_d_inner,
        /*kv_type=*/0u, /*rec_quant=*/0u, wire);
    check(enc.ok() && !wire.empty(), "encode_chsp_page failed: " + enc.message);

    MongrelKvConfig cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;
    MongrelKvLoadRequest req;
    req.has_inline_page = true;
    req.inline_page_bytes = wire;
    req.tenant_id = tenant_id;
    MongrelKvVerifiedPage vp;
    const auto lerr = load_and_verify_mongrel_kv(cfg, req, vp);
    check(lerr.ok(), "load_and_verify_mongrel_kv CHSP failed: " + lerr.message);
    vp.cache_generation = generation;
    return vp;
}

void run_test(const fs::path & tmp) {
    constexpr uint32_t kCtx = 512u;
    const fs::path gguf_path = tmp / "nemotron_h_mk_graphs.gguf";
    const NemotronHHparams hp = write_synthetic_nemotron_h_gguf(gguf_path);

    auto eng = make_nemotron_h_engine(gguf_path.string(), gguf_path.string(), kCtx, 1);
    auto ref = make_nemotron_h_engine(gguf_path.string(), gguf_path.string(), kCtx, 1);
    eng->set_ignore_eos(true);
    eng->set_sampling(0.0f, 1.0f, 0, 1);
    ref->set_ignore_eos(true);
    ref->set_sampling(0.0f, 1.0f, 0, 1);
    check(ref->set_step_graphs(false), "eager reference must allow disabling step graphs");

    auto * eng_mk = eng->mongrel_kv_injector();
    auto * ref_mk = ref->mongrel_kv_injector();
    check(eng_mk != nullptr && ref_mk != nullptr, "nemotron_h must expose MongrelKvInjector");
    if (!eng_mk || !ref_mk) return;

    const auto page0 = make_verified_chsp(hp, kCtx, 12u, 1000u, "nemotron-t0", 1u);

    // Phase 1: Normal request warms up, captures, and replays decode graph.
    const std::vector<uint32_t> p_norm1 = {1u, 5u, 9u, 13u, 17u, 21u, 25u, 29u};
    const auto out1_eng = run_greedy(*eng, p_norm1, 6u);
    const auto lg1_eng = read_logits(*eng);
    const auto out1_ref = run_greedy(*ref, p_norm1, 6u);
    const auto lg1_ref = read_logits(*ref);
    check(out1_eng == out1_ref && max_abs_diff(lg1_eng, lg1_ref) == 0.0f,
          "Phase 1 normal request graph vs eager mismatch");
    const GraphStats gs1 = get_graph_stats(*eng);
    check(gs1.captures == 1u && gs1.replays == 3u && gs1.invalidations == 0u,
          "Phase 1 expected captures=1 replays=3 invalidations=0, got " +
              std::to_string(gs1.captures) + "/" + std::to_string(gs1.replays) + "/" +
              std::to_string(gs1.invalidations));

    const std::vector<uint32_t> p_norm3 = {2u, 6u, 10u, 14u, 18u, 22u, 26u, 30u, 34u, 38u};
    const auto out3_base = run_greedy(*ref, p_norm3, 6u);
    const auto lg3_base = read_logits(*ref);

    // Phase 2: Cold CHSP inject populates GPU cache and preserves captured decode graph.
    const auto st0 = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st0.hits == 0u && st0.misses == 0u && st0.entries == 0u && st0.bytes == 0u,
          "Phase 2 expected empty initial GPU cache");
    const std::vector<uint32_t> p_suffix = {3u, 11u, 19u, 27u};

    // Phase 2a: Page with cache_generation == 0 must skip both GPU cache lookup and insert.
    {
        auto page_gen0 = page0;
        page_gen0.cache_generation = 0u;
        check(eng_mk->inject_mongrel_kv(0, page_gen0).empty(), "Phase 2a gen0 inject 1 failed");
        check(ref_mk->inject_mongrel_kv(0, page_gen0).empty(), "Phase 2a ref gen0 inject failed");
        const auto out_g0_1 = run_greedy(*eng, p_suffix, 6u);
        const auto lg_g0_1 = read_logits(*eng);
        const auto out_g0_ref = run_greedy(*ref, p_suffix, 6u);
        const auto lg_g0_ref = read_logits(*ref);
        check(out_g0_1 == out_g0_ref && max_abs_diff(lg_g0_1, lg_g0_ref) == 0.0f,
              "Phase 2a gen0 graph vs eager mismatch");
        eng_mk->clear_mongrel_kv(0);
        ref_mk->clear_mongrel_kv(0);

        check(eng_mk->inject_mongrel_kv(0, page_gen0).empty(), "Phase 2a gen0 inject 2 failed");
        check(run_greedy(*eng, p_suffix, 6u) == out_g0_ref, "Phase 2a gen0 repeat mismatch");
        eng_mk->clear_mongrel_kv(0);
        const auto st_g0 = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st_g0.hits == 0u && st_g0.misses == 0u && st_g0.entries == 0u &&
              st_g0.bytes == 0u && st_g0.evictions == 0u,
              "Phase 2a cache_generation == 0 must skip GPU cache lookup and insert");
    }

    check(eng_mk->inject_mongrel_kv(0, page0).empty(), "Phase 2 eng inject failed");
    check(ref_mk->inject_mongrel_kv(0, page0).empty(), "Phase 2 ref inject failed");
    const auto st2 = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st2.misses == 1u && st2.hits == 0u && st2.entries == 1u && st2.bytes > 0u,
          "Phase 2 cold CHSP inject must record miss=1, hit=0, entries=1, bytes>0");
    const size_t entry_bytes = st2.bytes;

    const auto out2_eng = run_greedy(*eng, p_suffix, 6u);
    const auto lg2_eng = read_logits(*eng);
    const auto out2_ref = run_greedy(*ref, p_suffix, 6u);
    const auto lg2_ref = read_logits(*ref);
    check(out2_eng == out2_ref && max_abs_diff(lg2_eng, lg2_ref) == 0.0f,
          "Phase 2 CHSP graph vs eager mismatch");
    const GraphStats gs2 = get_graph_stats(*eng);
    check(gs2.captures == gs1.captures && gs2.invalidations == 0u && gs2.replays == gs1.replays + 15u,
          "Phase 2 CHSP inject must preserve captured decode graph");

    // Phase 3: clear_mongrel_kv -> normal request matches pre-injection baseline with zero graph invalidations.
    eng_mk->clear_mongrel_kv(0);
    ref_mk->clear_mongrel_kv(0);
    const auto out3_eng = run_greedy(*eng, p_norm3, 6u);
    const auto lg3_eng = read_logits(*eng);
    check(out3_eng == out3_base && max_abs_diff(lg3_eng, lg3_base) == 0.0f,
          "Phase 3 post-clear normal request mismatch vs clean baseline");
    const GraphStats gs3 = get_graph_stats(*eng);
    check(gs3.captures == gs1.captures && gs3.invalidations == 0u && gs3.replays == gs2.replays + 5u,
          "Phase 3 clear_mongrel_kv must preserve captured decode graph");

    // Phase 4: Re-inject same CHSP page hits warm GPU cache with bit-exact parity and preserved graph.
    check(eng_mk->inject_mongrel_kv(0, page0).empty(), "Phase 4 cached re-inject failed");
    const auto st4 = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st4.hits == 1u && st4.misses == 1u && st4.entries == 1u && st4.bytes == entry_bytes,
          "Phase 4 expected warm GPU cache hit (hits=1, misses=1)");
    const auto out4_eng = run_greedy(*eng, p_suffix, 6u);
    const auto lg4_eng = read_logits(*eng);
    check(out4_eng == out2_ref && max_abs_diff(lg4_eng, lg2_ref) == 0.0f,
          "Phase 4 cached CHSP parity mismatch");
    const GraphStats gs4 = get_graph_stats(*eng);
    check(gs4.captures == gs1.captures && gs4.invalidations == 0u && gs4.replays == gs3.replays + 5u,
          "Phase 4 cached CHSP must preserve captured decode graph");
    eng_mk->clear_mongrel_kv(0);

    // Phase 4b: cache_generation == 0 with a resident gen>=1 entry must neither hit nor evict it.
    {
        auto page_gen0 = page0;
        page_gen0.cache_generation = 0u;
        check(eng_mk->inject_mongrel_kv(0, page_gen0).empty(), "Phase 4b gen0 inject with warm cache failed");
        check(run_greedy(*eng, p_suffix, 6u) == out2_ref, "Phase 4b gen0 parity mismatch");
        eng_mk->clear_mongrel_kv(0);
        const auto st4b = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st4b.hits == st4.hits && st4b.misses == st4.misses &&
              st4b.entries == st4.entries && st4b.bytes == st4.bytes && st4b.evictions == st4.evictions,
              "Phase 4b gen0 inject must leave resident gen>=1 GPU cache untouched and never hit");
    }

    // Phase 5a: Tampered page on warm GPU cache hit fails closed without touching GPU state.
    {
        MongrelKvVerifiedPage tampered = page0;
        if (tampered.page_bytes.empty() && tampered.shared_page_bytes) {
            tampered.page_bytes = *tampered.shared_page_bytes;
        }
        tampered.shared_page_bytes.reset();
        tampered.immutable_verified = false;
        tampered.page_bytes.back() ^= 0x3Cu;
        const std::string terr = eng_mk->inject_mongrel_kv(0, tampered);
        check(!terr.empty() && terr.find("mongrel_kv_security_error") != std::string::npos,
              "Phase 5a tampered CHSP hit must fail closed, got: " + terr);
        const auto st5a = eng_mk->mongrel_kv_gpu_cache_stats();
        check(st5a.hits == st4.hits && st5a.misses == st4.misses,
              "Phase 5a tampered hit must not bump cache counters");
    }

    // Phase 5b: Generation invalidation + entry-cap & byte-cap LRU eviction + headroom guard.
    auto page_gen2 = page0;
    page_gen2.cache_generation = 2u;
    check(eng_mk->inject_mongrel_kv(0, page_gen2).empty(), "Phase 5b gen2 inject failed");
    eng_mk->clear_mongrel_kv(0);
    const auto st5b = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st5b.evictions == st4.evictions + 1u && st5b.misses == st4.misses + 1u && st5b.entries == 1u,
          "Phase 5b generation bump must evict stale entry and record miss");

    std::vector<MongrelKvVerifiedPage> extra;
    for (uint32_t i = 0; i < 4u; ++i) {
        extra.push_back(make_verified_chsp(hp, kCtx, 12u, 2000u + i * 31u, "nemotron-ev-" + std::to_string(i), 2u));
    }
    eng_mk->set_mongrel_kv_gpu_cache_limits({2u, kMongrelKvGpuCacheMaxBytes, 0u});
    for (size_t i = 0; i < 3u; ++i) {
        check(eng_mk->inject_mongrel_kv(0, extra[i]).empty(), "Phase 5b entry-cap inject failed");
        eng_mk->clear_mongrel_kv(0);
    }
    const auto st_ecap = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st_ecap.entries == 2u && st_ecap.bytes == 2u * entry_bytes && st_ecap.evictions >= st5b.evictions + 2u,
          "Phase 5b max_entries=2 must cap entries at 2 and evict LRU");

    // Byte-cap oversized refusal
    eng_mk->set_mongrel_kv_gpu_cache_limits({8u, entry_bytes - 1u, 0u});
    check(eng_mk->inject_mongrel_kv(0, extra[3]).empty(), "Phase 5b oversized inject failed");
    eng_mk->clear_mongrel_kv(0);
    check(eng_mk->mongrel_kv_gpu_cache_stats().entries == 0u &&
          eng_mk->mongrel_kv_gpu_cache_stats().bytes == 0u,
          "Phase 5b page exceeding max_bytes must not be cached");

    // Headroom-guard refusal
    eng_mk->set_mongrel_kv_gpu_cache_limits({8u, kMongrelKvGpuCacheMaxBytes, std::numeric_limits<size_t>::max() / 2u});
    const auto st_h0 = eng_mk->mongrel_kv_gpu_cache_stats();
    check(eng_mk->inject_mongrel_kv(0, extra[3]).empty(), "Phase 5b headroom-skipped inject failed");
    eng_mk->clear_mongrel_kv(0);
    const auto st_h1 = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st_h1.entries == 0u && st_h1.headroom_skips == st_h0.headroom_skips + 1u,
          "Phase 5b headroom guard must skip cache population");

    // Phase 5c: Hit-failure eviction + fallback (fault=2) and F2 upload rollback scrubbing (fault=1).
    eng_mk->set_mongrel_kv_gpu_cache_limits(MongrelKvGpuCacheLimits{});
    check(eng_mk->inject_mongrel_kv(0, page_gen2).empty(), "Phase 5c warm-up inject failed");
    eng_mk->clear_mongrel_kv(0);
    const auto st_w = eng_mk->mongrel_kv_gpu_cache_stats();
    eng_mk->inject_mongrel_kv_test_fault(2);
    check(eng_mk->inject_mongrel_kv(0, page_gen2).empty(),
          "Phase 5c hit-failure fallback must succeed via normal miss hydration");
    const auto st_fb = eng_mk->mongrel_kv_gpu_cache_stats();
    check(st_fb.hit_fallbacks == st_w.hit_fallbacks + 1u &&
          st_fb.evictions >= st_w.evictions + 1u &&
          st_fb.misses == st_w.misses + 1u &&
          st_fb.rollbacks == st_w.rollbacks + 1u,
          "Phase 5c hit fault must record hit_fallback, eviction, rollback, and miss fallback");
    const auto out_fb = run_greedy(*eng, p_suffix, 6u);
    const auto lg_fb = read_logits(*eng);
    check(out_fb == out2_ref && max_abs_diff(lg_fb, lg2_ref) == 0.0f,
          "Phase 5c hit-failure fallback parity mismatch");
    eng_mk->clear_mongrel_kv(0);

    const auto st_rb0 = eng_mk->mongrel_kv_gpu_cache_stats();
    eng_mk->inject_mongrel_kv_test_fault(1);
    const std::string rberr = eng_mk->inject_mongrel_kv(0, extra[0]);
    check(!rberr.empty() && rberr.find("mongrel_kv_io_error") != std::string::npos,
          "Phase 5c upload fault must return mongrel_kv_io_error, got: " + rberr);
    check(eng_mk->mongrel_kv_gpu_cache_stats().rollbacks == st_rb0.rollbacks + 1u,
          "Phase 5c upload fault must increment rollbacks");
    const auto out_post_rb = run_greedy(*eng, p_norm3, 6u);
    const auto lg_post_rb = read_logits(*eng);
    check(out_post_rb == out3_base && max_abs_diff(lg_post_rb, lg3_base) == 0.0f,
          "Phase 5c post-rollback normal request must match clean baseline bit-for-bit");

    const GraphStats gs5 = get_graph_stats(*eng);
    check(gs5.captures == gs1.captures && gs5.invalidations == 0u,
          "Phase 5 must never invalidate captured Nemotron-H decode graphs");
    const GraphStats gs_ref = get_graph_stats(*ref);
    check(gs_ref.captures == 0u && gs_ref.replays == 0u && gs_ref.invalidations == 0u,
          "eager reference must never capture or replay graphs");
    check(stream_healthy(), "CUDA device healthy after Nemotron-H MongrelKV graph & cache test");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::puts("nemotron-h-mongrelkv-graphs: skipped (no CUDA device)");
        return 77;
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp = fs::temp_directory_path() / ("tqllm_nemotron_mk_graphs_" + std::to_string(stamp));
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
    std::puts("nemotron-h-mongrelkv-graphs: ok");
    return 0;
}
