// Synthetic GPU end-to-end parity tests for the four engines migrated onto FullStepGraphRunner (#413):
//   - gemma4:     SWA + global + shared-KV + PLE + logit softcap across 512 -> 1024 graph buckets + first_logits
//   - nanbeige4:  looped BF16 with forked side_[0..1] aux streams across 512 -> 1024 graph buckets
//   - glm5next:   KDA + MLA + MoE stack across 2 interleaved serving slots (--np 2) vs eager verify()
//   - nemotron_h: Mamba-2 + NoPE GQA + MoE (stacked Q8_0) and DenseMlp under cudaStreamCaptureModeThreadLocal
#include "engine.hpp"
#include "gemma4_arch.hpp"
#include "gemma4_engine.hpp"
#include "gemma4_layout.hpp"
#include "gguf.hpp"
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
#include <map>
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

uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = int((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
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

std::vector<char> encode_q8_0(const std::vector<float> & vals) {
    if ((vals.size() % 32u) != 0u) throw std::invalid_argument("encode_q8_0: size must be multiple of 32");
    const size_t nb = vals.size() / 32u;
    std::vector<char> out(nb * 34u, 0);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(vals[b * 32u + i]));
        const float d = amax / 127.0f;
        const uint16_t dh = f32_to_f16_bits(d);
        char * dst = out.data() + b * 34u;
        std::memcpy(dst, &dh, 2);
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (size_t i = 0; i < 32u; ++i) {
            const int q = std::clamp(static_cast<int>(std::lround(vals[b * 32u + i] * inv)), -127, 127);
            dst[2u + i] = static_cast<char>(static_cast<int8_t>(q));
        }
    }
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
    void kv_f32s(const std::string & k, const std::vector<float> & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9u);
        put<uint32_t>(kv_buf, 6u);
        put<uint64_t>(kv_buf, v.size());
        for (float x : v) put<float>(kv_buf, x);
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

GraphStats get_graph_stats(const Engine & eng, const char * label) {
    GraphStats gs{};
    check(eng.graph_stats(gs), std::string(label) + ": engine exposes GraphStats");
    return gs;
}

void check_stats(const GraphStats & gs, uint64_t warmups, uint64_t captures, uint64_t replays,
                 uint64_t evictions, const std::string & msg) {
    const bool ok = gs.warmups == warmups && gs.captures == captures && gs.replays == replays &&
                    gs.evictions == evictions && gs.invalidations == 0;
    check(ok, msg + " (got w=" + std::to_string(gs.warmups) + " c=" + std::to_string(gs.captures) +
                  " r=" + std::to_string(gs.replays) + " e=" + std::to_string(gs.evictions) +
                  " i=" + std::to_string(gs.invalidations) + ")");
}

// Shared bucket-512 + 512->1024 capture/replay/parity test for prefix-reusing engines (gemma4, nanbeige4).
// Busts `ref`'s prefix cache before each step so `ref` always runs strictly eager (captures == 0, replays == 0).
void run_bucketed_parity(const char * label, Engine & eng, Engine & ref,
                         const std::vector<uint32_t> & p0, uint32_t vocab, bool check_first_logits) {
    eng.set_ignore_eos(true);
    eng.set_sampling(0.0f, 1.0f, 0, 1);
    ref.set_ignore_eos(true);
    ref.set_sampling(0.0f, 1.0f, 0, 1);

    auto bust_ref_prefix = [&] {
        // p0[0] and p_cross[0] are non-zero, so {0, 0} forces prefix_reuse == 0 and runs eagerly (n = 2).
        ref.spec_begin({0u, 0u}, 0u, 0);
        ref.spec_finish(nullptr);
    };

    // Bucket 512: prefill emits token 0, then 5 single-token decode steps (Warmup -> Capture -> Replay x3).
    eng.spec_begin(p0, 6u, 0);
    if (check_first_logits) {
        std::vector<float> fl;
        check(eng.first_logits(fl) && fl.size() == vocab,
              std::string(label) + ": first_logits populated right after spec_begin");
        const uint32_t fl_argmax = static_cast<uint32_t>(std::max_element(fl.begin(), fl.end()) - fl.begin());
        check(eng.spec_advance(), std::string(label) + ": first spec_advance succeeds");
        check(!eng.spec_tokens(0).empty() && eng.spec_tokens(0)[0] == fl_argmax,
              std::string(label) + ": first token matches first_logits argmax");
    }
    while (eng.spec_advance()) {}
    if (check_first_logits) {
        std::vector<float> later_fl;
        check(!eng.first_logits(later_fl), std::string(label) + ": first_logits refused after decode moved on");
    }
    const auto out_b512 = eng.spec_finish(nullptr);
    check(out_b512.size() == 6u, std::string(label) + ": generated 6 tokens in bucket 512");
    check_stats(get_graph_stats(eng, label), 1u, 1u, 3u, 0u,
                std::string(label) + ": bucket 512 ran 1 warmup, 1 capture, 3 replays");

    std::vector<uint32_t> prefix = p0;
    bool b512_match = true;
    for (size_t i = 0; i < out_b512.size(); ++i) {
        if (i > 0u) bust_ref_prefix();
        ref.spec_begin(prefix, 1u, 0);
        ref.spec_advance();
        const auto got = ref.spec_finish(nullptr);
        if (got.size() != 1u || got[0] != out_b512[i]) b512_match = false;
        prefix.push_back(out_b512[i]);
    }
    check(b512_match, std::string(label) + ": bucket 512 Warmup->Capture->Replay greedy tokens match eager prefill");
    check_stats(get_graph_stats(ref, label), 0u, 0u, 0u, 0u,
                std::string(label) + ": eager reference stayed strictly non-graph in bucket 512");

    // Bucket 512 -> 1024 crossing: prefill 510 tokens (pos 0..509), then 5 single-token decode steps:
    // pos 510, 511 -> Replay(512) x2; pos 512 -> Warmup(1024); pos 513 -> Capture(1024); pos 514 -> Replay(1024).
    std::vector<uint32_t> p_cross(510u);
    for (size_t i = 0; i < p_cross.size(); ++i) {
        p_cross[i] = 1u + static_cast<uint32_t>((i * 11u + 3u) % (vocab - 2u));
    }
    eng.spec_begin(p_cross, 6u, 0);
    while (eng.spec_advance()) {}
    const auto out_cross = eng.spec_finish(nullptr);
    const auto lg_cross = read_logits(eng);
    check_stats(get_graph_stats(eng, label), 2u, 2u, 6u, 0u,
                std::string(label) + ": bucket 512->1024 crossing ran 2 warmups, 2 captures, 6 replays");

    // The same steps without graphs: the same kernels on the same K/V, so tokens and logits must be equal bit for bit.
    check(ref.set_step_graphs(false), std::string(label) + ": engine can run its steps without graphs");
    bust_ref_prefix();
    ref.spec_begin(p_cross, 6u, 0);
    while (ref.spec_advance()) {}
    const auto out_eager = ref.spec_finish(nullptr);
    const float cross_diff = max_abs_diff(lg_cross, read_logits(ref));
    check(out_cross.size() == 6u && out_eager == out_cross && cross_diff == 0.0f,
          std::string(label) + ": bucket 512->1024 crossing equals the same steps without graphs (diff=" +
              std::to_string(cross_diff) + ")");

    // One prompt pass over all tokens rounds differently (GEMM instead of one-row kernels): same greedy token.
    std::vector<uint32_t> cross_ref_in = p_cross;
    for (size_t i = 0; i + 1u < out_cross.size(); ++i) cross_ref_in.push_back(out_cross[i]);
    bust_ref_prefix();
    ref.spec_begin(cross_ref_in, 1u, 0);
    ref.spec_advance();
    const auto cross_last = ref.spec_finish(nullptr);
    check(cross_last.size() == 1u && !out_cross.empty() && cross_last[0] == out_cross.back(),
          std::string(label) + ": bucket 512->1024 crossing greedy token matches one prompt pass");
    check_stats(get_graph_stats(ref, label), 0u, 0u, 0u, 0u,
                std::string(label) + ": eager reference stayed strictly non-graph across bucket crossing");
    check(stream_healthy(), std::string(label) + ": CUDA device healthy after graph capture and replay");
}

// 1. Gemma 4: dense + SWA + global + shared-KV + PLE across bucket 512 and bucket 1024.
void test_gemma4_graph_runner(const fs::path & dir) {
    const fs::path path = dir / "gemma4_mini.gguf";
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

    uint32_t seed = 10u;
    for (const auto & spec : gemma4_expected_tensor_specs(hp, /*fused_moe_gate_up=*/true, /*include_optional=*/true)) {
        if (spec.name == "output.weight") continue;  // test tied embeddings + host-staged PLE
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

    auto eng = make_gemma4_engine(path.string(), path.string(), 1024u, 1);
    auto ref = make_gemma4_engine(path.string(), path.string(), 1024u, 1);
    run_bucketed_parity("gemma4", *eng, *ref, {1u, 7u, 13u, 29u, 42u}, V, /*check_first_logits=*/true);
}

// 2. Nanbeige 4: looped BF16 with forked side_[0..1] aux streams across bucket 512 and bucket 1024.
void test_nanbeige4_graph_runner(const fs::path & dir) {
    const fs::path hf = dir / "nanbeige4_mini";
    fs::create_directories(hf);
    constexpr uint64_t L = 2, LOOPS = 2, H = 128, NH = 4, NKV = 2, HD = 128, FF = 256, V = 64;

    std::ofstream(hf / "config.json")
        << "{\"architectures\":[\"NanbeigeForCausalLM\"],\"num_hidden_layers\":" << L
        << ",\"hidden_size\":" << H << ",\"intermediate_size\":" << FF
        << ",\"num_attention_heads\":" << NH << ",\"num_key_value_heads\":" << NKV
        << ",\"head_dim\":" << HD << ",\"vocab_size\":" << V
        << ",\"max_position_embeddings\":2048,\"rope_theta\":1000000,\"rms_norm_eps\":1e-05,\"num_loops\":" << LOOPS << "}";

    std::string vocab_json = "{";
    for (uint64_t i = 0; i + 1u < V; ++i) {
        if (i) vocab_json += ",";
        vocab_json += "\"t" + std::to_string(i) + "\":" + std::to_string(i);
    }
    vocab_json += "}";
    std::ofstream(hf / "tokenizer.json")
        << "{\"model\":{\"vocab\":" << vocab_json << ",\"merges\":[]},\"added_tokens\":[{\"id\":" << (V - 1u)
        << ",\"content\":\"<eos>\",\"special\":true}]}";
    std::ofstream(hf / "tokenizer_config.json") << "{\"eos_token\":\"<eos>\"}";

    struct St {
        std::vector<uint64_t> shape;
        std::vector<char> bytes;
    };
    std::map<std::string, St> ts;
    uint32_t seed = 200u;
    auto add_bf = [&](const std::string & name, std::vector<uint64_t> sh, float amp, bool is_norm = false) {
        const uint64_t n = numel(sh);
        std::vector<float> vals = det_values(static_cast<size_t>(n), seed++, amp);
        if (is_norm) {
            for (float & v : vals) v += 1.0f;
        }
        ts[name] = {std::move(sh), encode_bf16(vals)};
    };
    add_bf("model.embed_tokens.weight", {V, H}, 0.35f);
    add_bf("lm_head.weight", {V, H}, 0.25f / std::sqrt(static_cast<float>(H)));
    add_bf("model.norm.weight", {H}, 0.05f, true);
    for (uint64_t l = 0; l < L; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add_bf(p + "input_layernorm.weight", {H}, 0.05f, true);
        add_bf(p + "post_attention_layernorm.weight", {H}, 0.05f, true);
        add_bf(p + "self_attn.q_proj.weight", {NH * HD, H}, 0.15f / std::sqrt(static_cast<float>(H)));
        add_bf(p + "self_attn.k_proj.weight", {NKV * HD, H}, 0.15f / std::sqrt(static_cast<float>(H)));
        add_bf(p + "self_attn.v_proj.weight", {NKV * HD, H}, 0.15f / std::sqrt(static_cast<float>(H)));
        add_bf(p + "self_attn.o_proj.weight", {H, NH * HD}, 0.15f / std::sqrt(static_cast<float>(NH * HD)));
        add_bf(p + "mlp.gate_proj.weight", {FF, H}, 0.15f / std::sqrt(static_cast<float>(H)));
        add_bf(p + "mlp.up_proj.weight", {FF, H}, 0.15f / std::sqrt(static_cast<float>(H)));
        add_bf(p + "mlp.down_proj.weight", {H, FF}, 0.15f / std::sqrt(static_cast<float>(FF)));
    }

    std::string hdr = "{";
    uint64_t off = 0;
    for (const auto & [name, st] : ts) {
        if (hdr.size() > 1u) hdr += ",";
        hdr += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t i = 0; i < st.shape.size(); ++i) hdr += (i ? "," : "") + std::to_string(st.shape[i]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + st.bytes.size()) + "]}";
        off += st.bytes.size();
    }
    hdr += "}";
    while ((hdr.size() % 8u) != 0u) hdr += " ";
    std::ofstream sf(hf / "model.safetensors", std::ios::binary);
    const uint64_t hlen = hdr.size();
    sf.write(reinterpret_cast<const char *>(&hlen), 8);
    sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto & [name, st] : ts) sf.write(st.bytes.data(), static_cast<std::streamsize>(st.bytes.size()));
    sf.flush();

    auto eng = make_nanbeige_engine(hf.string(), "", 1024u);
    auto ref = make_nanbeige_engine(hf.string(), "", 1024u);
    run_bucketed_parity("nanbeige4", *eng, *ref, {2u, 9u, 15u, 27u, 33u}, V, /*check_first_logits=*/false);
}

#ifdef TQLLM_HAS_MOE_ENGINES
// 3. GLM-5.3-Flash: KDA + MLA + MoE stack across interleaved serving slots (--np 2 and --np 17) vs eager verify().
void test_glm5next_graph_runner(const fs::path & dir, bool expect_graphs) {
    const fs::path path = dir / "glm5next_mini.gguf";
    constexpr uint32_t NL = 2, DENSE = 1, H = 768, HEADS = 2, KDA_D = 32, CONV = 4;
    constexpr uint32_t QLORA = 32, KVLORA = 32, DK = 32, DV = 32, V = 64, FF = 64;
    constexpr uint32_t EXP = 4, TOPK = 2, EXP_FF = 256, SH_FF = 64, IDX_TOPK = 128;
    constexpr uint32_t D = HEADS * KDA_D;

    GgufBuilder g;
    g.kv_str("general.architecture", "glm5next");
    g.kv_u32("glm5next.block_count", NL);
    g.kv_u32("glm5next.leading_dense_block_count", DENSE);
    g.kv_u32("glm5next.embedding_length", H);
    g.kv_u32("glm5next.attention.head_count", HEADS);
    g.kv_u32s("glm5next.attention.head_count_kv", {0u, HEADS});
    g.kv_u32("glm5next.kda.head_dim", KDA_D);
    g.kv_u32("glm5next.ssm.conv_kernel", CONV);
    g.kv_u32("glm5next.hyper_connection.count", 4u);
    g.kv_u32("glm5next.hyper_connection.sinkhorn_iterations", 4u);
    g.kv_f32("glm5next.hyper_connection.epsilon", 1e-6f);
    g.kv_u32("glm5next.attention.q_lora_rank", QLORA);
    g.kv_u32("glm5next.attention.kv_lora_rank", KVLORA);
    g.kv_u32("glm5next.attention.key_length_mla", DK);
    g.kv_u32("glm5next.attention.value_length_mla", DV);
    g.kv_f32("glm5next.attention.layer_norm_rms_epsilon", 1e-6f);
    g.kv_f32("glm5next.kda.gate_lower_bound", -5.0f);
    g.kv_u32("glm5next.vocab_size", V);
    g.kv_u32("glm5next.feed_forward_length", FF);
    g.kv_u32("glm5next.expert_count", EXP);
    g.kv_u32("glm5next.expert_used_count", TOPK);
    g.kv_u32("glm5next.expert_feed_forward_length", EXP_FF);
    g.kv_u32("glm5next.expert_shared_feed_forward_length", SH_FF);
    g.kv_u32("glm5next.expert_gating_func", 2u);
    g.kv_u32("glm5next.expert_weights_norm", 1u);
    g.kv_f32("glm5next.expert_weights_scale", 1.0f);
    g.kv_u32("glm5next.attention.indexer.top_k", IDX_TOPK);
    g.kv_f32s("glm5next.swiglu_clamp_exp", {7.0f, 7.0f});
    g.kv_f32s("glm5next.swiglu_clamp_shexp", {7.0f, 7.0f});
    g.kv_u32("tokenizer.ggml.eos_token_id", V - 1u);

    uint32_t seed = 400u;
    auto add_f32 = [&](const std::string & name, std::vector<uint64_t> ne, float amp, float bias = 0.0f) {
        auto v = det_values(static_cast<size_t>(numel(ne)), seed++, amp);
        for (float & x : v) x += bias;
        g.add_tensor(name, std::move(ne), GGML_F32, encode_f32(v));
    };
    auto add_q8 = [&](const std::string & name, std::vector<uint64_t> ne, float amp) {
        auto v = det_values(static_cast<size_t>(numel(ne)), seed++, amp);
        g.add_tensor(name, std::move(ne), GGML_Q8_0, encode_q8_0(v));
    };

    add_f32("token_embd.weight", {H, V}, 0.25f);
    add_f32("output_norm.weight", {H}, 0.05f, 1.0f);
    add_f32("output.weight", {H, V}, 0.15f / std::sqrt(static_cast<float>(H)));

    for (uint32_t l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight", {H}, 0.05f, 1.0f);
        add_f32(p + "ffn_norm.weight", {H}, 0.05f, 1.0f);
        for (const char * k : {"attn", "ffn"}) {
            const std::string hc = p + "hc_" + k;
            add_f32(hc + "_fn.weight", {4u * H, 24u}, 0.05f / std::sqrt(static_cast<float>(4u * H)));
            add_f32(hc + "_base.weight", {24u}, 0.05f);
            add_f32(hc + "_scale.weight", {3u}, 0.02f, 0.1f);
        }
        if (l == 0u) {
            add_f32(p + "attn_q.weight", {H, D}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "attn_k.weight", {H, D}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "attn_v.weight", {H, D}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "ssm_f_a.weight", {H, 32u}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "ssm_g_a.weight", {H, 32u}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "ssm_beta.weight", {H, HEADS}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "ssm_f_b.weight", {32u, D}, 0.10f / std::sqrt(32.0f));
            add_f32(p + "ssm_g_b.weight", {32u, D}, 0.10f / std::sqrt(32.0f));
            add_f32(p + "ssm_conv1d_q.weight", {CONV, D}, 0.10f);
            add_f32(p + "ssm_conv1d_k.weight", {CONV, D}, 0.10f);
            add_f32(p + "ssm_conv1d_v.weight", {CONV, D}, 0.10f);
            add_f32(p + "ssm_dt.bias", {D}, 0.10f);
            add_f32(p + "ssm_a", {HEADS}, 0.10f, 1.0f);
            add_f32(p + "ssm_norm.weight", {KDA_D}, 0.05f, 1.0f);
            add_q8(p + "attn_output.weight", {D, H}, 0.10f / std::sqrt(static_cast<float>(D)));
            add_f32(p + "ffn_gate.weight", {H, FF}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "ffn_up.weight", {H, FF}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_q8(p + "ffn_down.weight", {FF, H}, 0.10f / std::sqrt(static_cast<float>(FF)));
        } else {
            add_f32(p + "attn_q_a.weight", {H, QLORA}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "attn_q_a_norm.weight", {QLORA}, 0.05f, 1.0f);
            add_f32(p + "attn_q_b.weight", {QLORA, HEADS * DK}, 0.10f / std::sqrt(static_cast<float>(QLORA)));
            add_f32(p + "attn_kv_a_mqa.weight", {H, KVLORA}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "attn_kv_a_norm.weight", {KVLORA}, 0.05f, 1.0f);
            add_f32(p + "attn_k_b.weight", {DK, KVLORA, HEADS}, 0.10f / std::sqrt(static_cast<float>(DK)));
            add_f32(p + "attn_v_b.weight", {KVLORA, DV, HEADS}, 0.10f / std::sqrt(static_cast<float>(KVLORA)));
            add_q8(p + "attn_output.weight", {HEADS * DV, H}, 0.10f / std::sqrt(static_cast<float>(HEADS * DV)));
            add_f32(p + "ffn_gate_inp.weight", {H, EXP}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "exp_probs_b.bias", {EXP}, 0.05f);
            add_q8(p + "ffn_gate_exps.weight", {H, EXP_FF, EXP}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_q8(p + "ffn_up_exps.weight", {H, EXP_FF, EXP}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_q8(p + "ffn_down_exps.weight", {EXP_FF, H, EXP}, 0.10f / std::sqrt(static_cast<float>(EXP_FF)));
            add_f32(p + "ffn_gate_shexp.weight", {H, SH_FF}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_f32(p + "ffn_up_shexp.weight", {H, SH_FF}, 0.10f / std::sqrt(static_cast<float>(H)));
            add_q8(p + "ffn_down_shexp.weight", {SH_FF, H}, 0.10f / std::sqrt(static_cast<float>(SH_FF)));
        }
    }
    g.write(path);

    auto eng = make_glm5next_engine(path.string(), 64u, "", /*slots=*/2);
    const std::vector<uint32_t> seq0 = {1u, 5u, 9u, 14u, 22u, 31u, 40u, 49u};
    const std::vector<uint32_t> seq1 = {3u, 11u, 19u, 27u, 35u, 43u, 51u, 59u};
    std::vector<uint32_t> got0(seq0.size()), got1(seq1.size());

    // Interleave slot 0 and slot 1 through Warmup (step 0) -> Capture (step 1) -> Replay (steps 2..7).
    eng->select_slot(0);
    for (size_t i = 0; i < 4u; ++i) got0[i] = eng->step(seq0[i], static_cast<uint32_t>(i), true, nullptr);
    eng->select_slot(1);
    for (size_t i = 0; i < 4u; ++i) got1[i] = eng->step(seq1[i], static_cast<uint32_t>(i), true, nullptr);
    eng->select_slot(0);
    for (size_t i = 4u; i < seq0.size(); ++i) got0[i] = eng->step(seq0[i], static_cast<uint32_t>(i), true, nullptr);
    const auto lg0 = read_logits(*eng);
    eng->select_slot(1);
    for (size_t i = 4u; i < seq1.size(); ++i) got1[i] = eng->step(seq1[i], static_cast<uint32_t>(i), true, nullptr);
    const auto lg1 = read_logits(*eng);

    if (expect_graphs) {
        check_stats(get_graph_stats(*eng, "glm5next"), 2u, 2u, 12u, 0u,
                    "glm5next: 2 interleaved slots ran 2 warmups, 2 captures, 12 replays");
    } else {
        check_stats(get_graph_stats(*eng, "glm5next"), 0u, 0u, 0u, 0u,
                    "glm5next: TQLLM_DEBUG=glm_no_graph disables all graph warmups/captures/replays");
    }

    // Eager reference via multi-token verify() (in_block_ == true bypasses graph capture).
    auto ref = make_glm5next_engine(path.string(), 64u, "", /*slots=*/1);
    std::vector<uint32_t> ref0(seq0.size()), ref1(seq1.size());
    ref->verify(seq0.data(), static_cast<int>(seq0.size()), 0u, ref0.data());
    const float diff0 = max_abs_diff(lg0, read_logits(*ref));
    ref->verify(seq1.data(), static_cast<int>(seq1.size()), 0u, ref1.data());
    const float diff1 = max_abs_diff(lg1, read_logits(*ref));
    check_stats(get_graph_stats(*ref, "glm5next_ref"), 0u, 0u, 0u, 0u,
                "glm5next: verify() reference stayed strictly non-graph");

    check(got0 == ref0 && diff0 < 5e-2f,
          "glm5next: slot 0 greedy tokens & logits match eager verify() (diff=" + std::to_string(diff0) + ")");
    check(got1 == ref1 && diff1 < 5e-2f,
          "glm5next: slot 1 greedy tokens & logits match eager verify() (diff=" + std::to_string(diff1) + ")");

    // Reset slot 0 back to pos == 0 and replay using the already-captured slot-0 graph.
    eng->select_slot(0);
    std::vector<uint32_t> replay0(4u);
    for (size_t i = 0; i < replay0.size(); ++i) replay0[i] = eng->step(seq0[i], static_cast<uint32_t>(i), true, nullptr);
    check(std::equal(replay0.begin(), replay0.end(), ref0.begin()),
          "glm5next: pos==0 reset + cached graph replay matches eager verify()");
    if (expect_graphs) {
        check_stats(get_graph_stats(*eng, "glm5next"), 2u, 2u, 16u, 0u,
                    "glm5next: pos==0 reset reused cached slot-0 graph without recapture");

        // Multi-slot (>16) coverage: verify gpol.max_slots = slot_.size() holds all 17 slots without LRU thrashing.
        auto eng17 = make_glm5next_engine(path.string(), 32u, "", /*slots=*/17);
        std::vector<uint32_t> s0_got(4u);
        for (int s = 0; s < 17; ++s) {
            eng17->select_slot(s);
            for (uint32_t p = 0; p < 3u; ++p) {
                const uint32_t tok = (s == 0) ? seq0[p] : static_cast<uint32_t>((s * 3 + int(p) + 1) % int(V - 1));
                const uint32_t nxt = eng17->step(tok, p, true, nullptr);
                if (s == 0) s0_got[p] = nxt;
            }
        }
        eng17->select_slot(0);
        s0_got[3] = eng17->step(seq0[3], 3u, true, nullptr);
        check_stats(get_graph_stats(*eng17, "glm5next_np17"), 17u, 17u, 18u, 0u,
                    "glm5next: --np 17 caches all 17 slot graphs with 0 evictions");
        check(std::equal(s0_got.begin(), s0_got.end(), ref0.begin()),
              "glm5next: --np 17 slot 0 replay matches eager verify()");
    }
    check(stream_healthy(), "glm5next: CUDA device healthy after multi-slot graph capture and replay");
}
#endif  // TQLLM_HAS_MOE_ENGINES

// 4. Nemotron-H: both MoE (M, A, E) and dense (M, A, -) under cudaStreamCaptureModeThreadLocal.
void run_nemotron_case(const fs::path & path, bool is_moe, const char * label) {
    constexpr uint32_t V = 64, H = 128, HD = 128, FF = 128, NL = 3;
    constexpr uint32_t SSM_CONV = 4, SSM_INNER = 128, SSM_STATE = 16, SSM_HEADS = 4, SSM_GROUPS = 2;
    constexpr uint32_t EXP = 4, TOPK = 2;
    const std::string arch = is_moe ? "nemotron_h_moe" : "nemotron_h";
    const std::string p = arch + ".";

    GgufBuilder g;
    g.kv_str("general.architecture", arch);
    g.kv_u32(p + "block_count", NL);
    g.kv_u32(p + "vocab_size", V);
    g.kv_u32(p + "context_length", 128u);
    g.kv_u32(p + "embedding_length", H);
    g.kv_u32(p + "attention.key_length", HD);
    g.kv_u32(p + "attention.value_length", HD);
    g.kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-5f);
    g.kv_u32s(p + "attention.head_count", {2u, 2u, 2u});
    g.kv_u32s(p + "attention.head_count_kv", {0u, 1u, 0u});
    g.kv_u32s(p + "feed_forward_length", {0u, 0u, FF});
    g.kv_u32(p + "ssm.conv_kernel", SSM_CONV);
    g.kv_u32(p + "ssm.inner_size", SSM_INNER);
    g.kv_u32(p + "ssm.state_size", SSM_STATE);
    g.kv_u32(p + "ssm.time_step_rank", SSM_HEADS);
    g.kv_u32(p + "ssm.group_count", SSM_GROUPS);
    if (is_moe) {
        g.kv_u32(p + "expert_count", EXP);
        g.kv_u32(p + "expert_used_count", TOPK);
        g.kv_u32(p + "expert_feed_forward_length", FF);
        g.kv_u32(p + "expert_shared_feed_forward_length", FF);
        g.kv_u32(p + "expert_shared_count", 1u);
        g.kv_u32(p + "expert_weights_norm", 1u);
        g.kv_f32(p + "expert_weights_scale", 1.0f);
    }
    g.add_minimal_tokenizer(V);

    NemotronHHparams hp{};
    hp.arch = arch;
    hp.n_layer_all = NL;
    hp.n_layer_trunk = NL;
    hp.vocab_size = V;
    hp.context_length = 128u;
    hp.n_embd = H;
    hp.n_embd_head_k = HD;
    hp.n_embd_head_v = HD;
    hp.n_head = {0u, 2u, 0u};
    hp.n_head_kv = {0u, 1u, 0u};
    hp.n_ff = {0u, 0u, FF};
    hp.layer_types = {NemotronHLayerType::Mamba2, NemotronHLayerType::Attention,
                      is_moe ? NemotronHLayerType::MoE : NemotronHLayerType::DenseMlp};
    hp.ssm_d_conv = SSM_CONV;
    hp.ssm_d_inner = SSM_INNER;
    hp.ssm_d_state = SSM_STATE;
    hp.ssm_n_head = SSM_HEADS;
    hp.ssm_n_group = SSM_GROUPS;
    hp.ssm_head_dim = SSM_INNER / SSM_HEADS;
    hp.n_mamba_layers = 1u;
    hp.n_attn_layers = 1u;
    if (is_moe) {
        hp.n_expert = EXP;
        hp.n_expert_used = TOPK;
        hp.n_ff_exp = FF;
        hp.n_ff_shexp = FF;
        hp.n_expert_shared = 1u;
        hp.n_moe_layers = 1u;
    } else {
        hp.n_mlp_layers = 1u;
    }

    uint32_t seed = is_moe ? 600u : 700u;
    for (const auto & spec : nemotron_h_tensor_inventory(hp, /*include_mtp=*/false)) {
        if (!spec.required && spec.name != "output.weight") continue;
        const uint64_t n = numel(spec.ne);
        if (spec.name == "token_embd.weight") {
            g.add_tensor(spec.name, spec.ne, GGML_BF16, encode_bf16(det_values(static_cast<size_t>(n), seed++, 0.30f)));
        } else if (spec.ne.size() == 1u || spec.name.find("ssm_conv1d") != std::string::npos ||
                   spec.name.find("ssm_a") != std::string::npos || spec.name.find("ssm_d") != std::string::npos ||
                   spec.name.find("ssm_norm") != std::string::npos) {
            auto v = det_values(static_cast<size_t>(n), seed++, 0.08f);
            if (spec.name.find("norm") != std::string::npos || spec.name.find("ssm_d") != std::string::npos) {
                for (float & x : v) x += 1.0f;
            } else if (spec.name.find("ssm_a") != std::string::npos) {
                for (float & x : v) x -= 1.0f;
            }
            g.add_tensor(spec.name, spec.ne, GGML_F32, encode_f32(v));
        } else {
            const float amp = 0.14f / std::sqrt(static_cast<float>(spec.ne[0]));
            g.add_tensor(spec.name, spec.ne, GGML_Q8_0, encode_q8_0(det_values(static_cast<size_t>(n), seed++, amp)));
        }
    }
    g.write(path);

    auto eng = make_nemotron_h_engine(path.string(), path.string(), 128u, 1);
    eng->set_ignore_eos(true);
    eng->set_sampling(0.0f, 1.0f, 0, 1);

    // Step pos=0 (eager reset) -> pos=1 (Warmup) -> pos=2 (ThreadLocal Capture) -> pos=3..8 (Replay x6).
    const std::vector<uint32_t> seq = {4u, 12u, 18u, 25u, 31u, 37u, 45u, 52u, 58u};
    std::vector<uint32_t> got(seq.size());
    for (size_t i = 0; i < seq.size(); ++i) {
        got[i] = eng->step(seq[i], static_cast<uint32_t>(i), true, nullptr);
    }
    const auto lg_graph = read_logits(*eng);
    check_stats(get_graph_stats(*eng, label), 1u, 1u, 6u, 0u,
                std::string(label) + ": ThreadLocal path ran 1 warmup, 1 capture, 6 replays");

    // Eager reference via multi-token spec_begin(prefix, 1, 0) (n > 1 bypasses graphs).
    auto ref = make_nemotron_h_engine(path.string(), path.string(), 128u, 1);
    ref->set_ignore_eos(true);
    ref->set_sampling(0.0f, 1.0f, 0, 1);
    bool all_match = true;
    for (size_t len = 2u; len <= seq.size(); ++len) {
        const std::vector<uint32_t> sub(seq.begin(), seq.begin() + static_cast<ptrdiff_t>(len));
        ref->spec_begin(sub, 1u, 0);
        ref->spec_advance();
        const auto out = ref->spec_finish(nullptr);
        if (out.size() != 1u || out[0] != got[len - 1u]) all_match = false;
    }
    check_stats(get_graph_stats(*ref, label), 0u, 0u, 0u, 0u,
                std::string(label) + ": eager reference stayed strictly non-graph");
    const float diff = max_abs_diff(lg_graph, read_logits(*ref));
    check(all_match && diff < 5e-2f,
          std::string(label) + ": ThreadLocal Warmup->Capture->Replay greedy tokens & logits match eager (diff=" +
              std::to_string(diff) + ")");
    check(stream_healthy(), std::string(label) + ": CUDA device healthy after ThreadLocal capture and replay");
}

void test_nemotron_h_graph_runner(const fs::path & dir) {
    run_nemotron_case(dir / "nemotron_h_moe_mini.gguf", true, "nemotron_h_moe");
    run_nemotron_case(dir / "nemotron_h_dense_mini.gguf", false, "nemotron_h_dense");
}

}  // namespace

int main(int argc, char ** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::puts("graph_runner_engines: skipped (no CUDA device)");
        return 77;
    }
    const bool glm_no_graph_mode = (argc >= 2 && std::string(argv[1]) == "--glm-no-graph");
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp = fs::temp_directory_path() /
        (std::string("tqllm_graph_runner_engines") + (glm_no_graph_mode ? "_ng_" : "_") + std::to_string(stamp));
    fs::create_directories(tmp);
    struct Cleaner {
        fs::path p;
        ~Cleaner() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleaner{tmp};

    if (glm_no_graph_mode) {
#ifdef TQLLM_HAS_MOE_ENGINES
        try {
            test_glm5next_graph_runner(tmp, /*expect_graphs=*/false);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "  FAIL [glm5next_no_graph]: exception: %s\n", e.what());
            ++g_failures;
        }
        if (g_failures) return 1;
        std::puts("PASS glm5next_no_graph");
        std::puts("graph_runner_engines_glm_no_graph: ok");
        return 0;
#else
        std::puts("graph_runner_engines_glm_no_graph: skipped (TQLLM_MOE_ENGINES=OFF)");
        return 77;
#endif
    }

    const struct {
        const char * name;
        void (*fn)(const fs::path &);
    } cases[] = {
        {"gemma4", test_gemma4_graph_runner},
        {"nanbeige4", test_nanbeige4_graph_runner},
#ifdef TQLLM_HAS_MOE_ENGINES
        {"glm5next", [](const fs::path & d) { test_glm5next_graph_runner(d, /*expect_graphs=*/true); }},
#endif
        {"nemotron_h", test_nemotron_h_graph_runner},
    };
    int failed_cases = 0;
    for (const auto & c : cases) {
        const int before = g_failures;
        try {
            c.fn(tmp);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "  FAIL [%s]: exception: %s\n", c.name, e.what());
            ++g_failures;
        }
        if (g_failures == before) {
            std::printf("PASS %s\n", c.name);
        } else {
            std::printf("FAIL %s\n", c.name);
            ++failed_cases;
        }
    }
    if (failed_cases || g_failures) return 1;
    std::puts("graph_runner_engines: ok");
    return 0;
}
