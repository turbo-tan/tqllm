// GPU unit test for Qwen4 Flash-Next MongrelKV (MHSP) GPU hydrated cache, hit-failure eviction +
// miss fallback, F2 upload rollback scrubbing, and prefill planner room/chunk/block invariance
// (default and --exact on single-slot modes, plus tight-VRAM planner eviction reclaim).
// Registered with ctest label "gpu" and SKIP_RETURN_CODE 77 when no CUDA GPU is present.

#include "device_free_cuda.hpp"
#include "fn_engine.hpp"
#include "mongrelkv.hpp"
#include "mongrelkv_cache.hpp"
#include "packed_experts.hpp"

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
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace tqllm;
using namespace tqllm::flashnext;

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

template <class T>
void put_pod(std::vector<char> & buf, const T & v) {
    const auto * p = reinterpret_cast<const char *>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

void put_str(std::vector<char> & buf, const std::string & s) {
    put_pod<uint64_t>(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}

struct TensorSpec {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> ne;
    std::vector<char> data;
};

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

std::vector<char> make_f32_bytes(size_t count, float val) {
    std::vector<char> out(count * 4);
    for (size_t i = 0; i < count; ++i) std::memcpy(out.data() + i * 4, &val, 4);
    return out;
}

std::vector<char> make_f32_pattern(size_t count, std::mt19937 & rng, float scale) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<char> out(count * 4);
    for (size_t i = 0; i < count; ++i) {
        const float v = nd(rng);
        std::memcpy(out.data() + i * 4, &v, 4);
    }
    return out;
}

std::vector<char> make_bf16_pattern(size_t count, std::mt19937 & rng, float scale) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<char> out(count * 2);
    for (size_t i = 0; i < count; ++i) {
        const uint16_t b = f32_to_bf16(nd(rng));
        std::memcpy(out.data() + i * 2, &b, 2);
    }
    return out;
}

std::vector<char> make_quant_bytes(uint32_t type, size_t elems, std::mt19937 & rng) {
    uint64_t blk = 0, bpb = 0;
    if (!tqllm::gguf_block_layout(type, blk, bpb)) throw std::runtime_error("unsupported quant type in fixture");
    const size_t nblk = elems / size_t(blk);
    std::vector<char> raw(nblk * size_t(bpb));
    std::uniform_int_distribution<int> dist(0, 255);
    for (auto & c : raw) c = char(dist(rng));
    // FP16 2^-11 / 2^-12. The Q4_K / Q5_K blocks decode to positive weights only, so the sums do not cancel: with 2^-7 the
    // shared expert's output passes 65504 and the half-precision sums of --exact off turn a 256+ token chunk into inf / NaN.
    const uint16_t small_d = 0x1000;
    const uint16_t small_m = 0x0c00;
    for (size_t b = 0; b < nblk; ++b) {
        char * p = raw.data() + b * size_t(bpb);
        if (type == tqllm::GGML_Q4_K || type == tqllm::GGML_Q5_K) {
            std::memcpy(p, &small_d, 2);
            std::memcpy(p + 2, &small_m, 2);
            for (size_t j = 4; j < 16; ++j) p[j] = char(p[j] & 0x0F);
        } else if (type == tqllm::GGML_Q6_K) {
            std::memcpy(p + 208, &small_d, 2);
            for (size_t j = 192; j < 208; ++j) p[j] = char((int(uint8_t(p[j])) & 0x0F) - 8);
        } else if (type == tqllm::GGML_Q8_0 || type == tqllm::GGML_Q4_0 || type == tqllm::GGML_IQ4_NL) {
            std::memcpy(p, &small_d, 2);
        }
    }
    return raw;
}

constexpr uint32_t kH = 256, kHC = 2, kHCLR = 16, kEXP = 4, kTOPK = 2, kEFF = 256, kSFF = 256;
constexpr uint32_t kAH = 4, kAKVH = 1, kAD = 128, kROPY = 64;
constexpr uint32_t kKH = 1, kVH = 2, kSD = 128, kCK = 4;
constexpr uint32_t kIH = 4, kID = 128, kITOP = 2048, kVOC = 51200;
constexpr uint32_t kTRUNK = 2, kBLOCKS = 3;

void write_tiny_qwen4exp_gguf(const std::string & path) {
    std::mt19937 rng(2027);
    std::vector<TensorSpec> ts;
    auto add2 = [&](const std::string & n, uint32_t ty, uint64_t c0, uint64_t c1, std::vector<char> d) {
        ts.push_back({n, ty, {c0, c1}, std::move(d)});
    };
    auto add1 = [&](const std::string & n, uint32_t ty, uint64_t c0, std::vector<char> d) {
        ts.push_back({n, ty, {c0}, std::move(d)});
    };
    auto add3 = [&](const std::string & n, uint32_t ty, uint64_t c0, uint64_t c1, uint64_t c2, std::vector<char> d) {
        ts.push_back({n, ty, {c0, c1, c2}, std::move(d)});
    };

    add2("token_embd.weight", tqllm::GGML_Q4_K, kH, kVOC, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kVOC, rng));
    add2("per_layer_token_embd.weight", tqllm::GGML_BF16, kH, 16, make_bf16_pattern(size_t(kH) * 16, rng, 0.05f));
    add1("output_hc_norm.weight", tqllm::GGML_F32, kH * kHC, make_f32_bytes(kH * kHC, 1.f));
    add2("output_hc_down.weight", tqllm::GGML_BF16, kH * kHC, kHCLR, make_bf16_pattern(size_t(kH) * kHC * kHCLR, rng, 0.02f));
    add2("output_hc_up.weight", tqllm::GGML_BF16, kHCLR, kH * kHC, make_bf16_pattern(size_t(kHCLR) * kH * kHC, rng, 0.02f));
    add1("output_norm.weight", tqllm::GGML_F32, kH, make_f32_bytes(kH, 1.f));
    add2("output.weight", tqllm::GGML_Q4_K, kH, kVOC, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kVOC, rng));

    for (uint32_t l = 0; l < kBLOCKS; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add1(p + "hc_attn_norm.weight", tqllm::GGML_F32, kH * kHC, make_f32_bytes(kH * kHC, 1.f));
        add2(p + "hc_attn_down.weight", tqllm::GGML_BF16, kH * kHC, kHCLR, make_bf16_pattern(size_t(kH) * kHC * kHCLR, rng, 0.02f));
        add2(p + "hc_attn_up.weight", tqllm::GGML_BF16, kHCLR, kH * kHC, make_bf16_pattern(size_t(kHCLR) * kH * kHC, rng, 0.02f));
        add2(p + "hc_attn_inject.weight", tqllm::GGML_BF16, kH * kHC, kHC, make_bf16_pattern(size_t(kH) * kHC * kHC, rng, 0.02f));
        add1(p + "hc_ffn_norm.weight", tqllm::GGML_F32, kH * kHC, make_f32_bytes(kH * kHC, 1.f));
        add2(p + "hc_ffn_down.weight", tqllm::GGML_BF16, kH * kHC, kHCLR, make_bf16_pattern(size_t(kH) * kHC * kHCLR, rng, 0.02f));
        add2(p + "hc_ffn_up.weight", tqllm::GGML_BF16, kHCLR, kH * kHC, make_bf16_pattern(size_t(kHCLR) * kH * kHC, rng, 0.02f));
        add2(p + "hc_ffn_inject.weight", tqllm::GGML_BF16, kH * kHC, kHC, make_bf16_pattern(size_t(kH) * kHC * kHC, rng, 0.02f));
        add1(p + "attn_norm.weight", tqllm::GGML_F32, kH, make_f32_bytes(kH, 1.f));

        if (l == 0) {
            add2(p + "ple_key.weight", tqllm::GGML_Q4_K, kH, kH * kHC, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kH * kHC, rng));
            add2(p + "ple_value.weight", tqllm::GGML_Q4_K, kH, kH, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kH, rng));
            add1(p + "ple_norm_key.weight", tqllm::GGML_F32, kH * kHC, make_f32_bytes(kH * kHC, 1.f));
            add1(p + "ple_norm_query.weight", tqllm::GGML_F32, kH * kHC, make_f32_bytes(kH * kHC, 1.f));
            add1(p + "ple_norm_conv.weight", tqllm::GGML_F32, kH * kHC, make_f32_bytes(kH * kHC, 1.f));
            add2(p + "ple_conv1d.weight", tqllm::GGML_F32, kCK, kH * kHC, make_f32_pattern(size_t(kCK) * kH * kHC, rng, 0.05f));
            const uint32_t ch = (2 * kKH + kVH) * kSD;
            add2(p + "attn_qkv.weight", tqllm::GGML_Q4_K, kH, ch, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * ch, rng));
            add2(p + "attn_gate.weight", tqllm::GGML_Q4_K, kH, kVH * kSD, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kVH * kSD, rng));
            add2(p + "ssm_alpha.weight", tqllm::GGML_BF16, kH, kVH, make_bf16_pattern(size_t(kH) * kVH, rng, 0.02f));
            add2(p + "ssm_beta.weight", tqllm::GGML_BF16, kH, kVH, make_bf16_pattern(size_t(kH) * kVH, rng, 0.02f));
            add1(p + "ssm_a", tqllm::GGML_F32, kVH, make_f32_bytes(kVH, -0.5f));
            add1(p + "ssm_dt.bias", tqllm::GGML_F32, kVH, make_f32_bytes(kVH, 0.1f));
            add2(p + "ssm_conv1d.weight", tqllm::GGML_F32, kCK, ch, make_f32_pattern(size_t(kCK) * ch, rng, 0.05f));
            add1(p + "ssm_norm.weight", tqllm::GGML_F32, kSD, make_f32_bytes(kSD, 1.f));
            add2(p + "ssm_out.weight", tqllm::GGML_Q4_K, kVH * kSD, kH, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kVH) * kSD * kH, rng));
        } else {
            add2(p + "attn_q.weight", tqllm::GGML_Q4_K, kH, kAH * kAD * 2, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kAH * kAD * 2, rng));
            add2(p + "attn_k.weight", tqllm::GGML_Q4_K, kH, kAKVH * kAD, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kAKVH * kAD, rng));
            add2(p + "attn_v.weight", tqllm::GGML_Q4_K, kH, kAKVH * kAD, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kAKVH * kAD, rng));
            add1(p + "attn_q_norm.weight", tqllm::GGML_F32, kAD, make_f32_bytes(kAD, 1.f));
            add1(p + "attn_k_norm.weight", tqllm::GGML_F32, kAD, make_f32_bytes(kAD, 1.f));
            add2(p + "attn_output.weight", tqllm::GGML_Q4_K, kAH * kAD, kH, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kAH) * kAD * kH, rng));
            add2(p + "indexer.k_proj.weight", tqllm::GGML_BF16, kH, kID, make_bf16_pattern(size_t(kH) * kID, rng, 0.02f));
            add1(p + "indexer.k_norm.weight", tqllm::GGML_F32, kID, make_f32_bytes(kID, 1.f));
            add2(p + "indexer.q_proj.weight", tqllm::GGML_BF16, kH, kIH * kID, make_bf16_pattern(size_t(kH) * kIH * kID, rng, 0.02f));
            add1(p + "indexer.q_norm.weight", tqllm::GGML_F32, kID, make_f32_bytes(kID, 1.f));
            add2(p + "indexer.weights_proj.weight", tqllm::GGML_BF16, kH, kIH, make_bf16_pattern(size_t(kH) * kIH, rng, 0.02f));
        }

        add2(p + "ffn_gate_inp.weight", tqllm::GGML_F32, kH, kEXP, make_f32_pattern(size_t(kH) * kEXP, rng, 0.05f));
        add1(p + "ffn_gate_inp_shexp.weight", tqllm::GGML_F32, kH, make_f32_pattern(kH, rng, 0.05f));
        add2(p + "ffn_gate_shexp.weight", tqllm::GGML_Q4_K, kH, kSFF, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kSFF, rng));
        add2(p + "ffn_up_shexp.weight", tqllm::GGML_Q4_K, kH, kSFF, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kH) * kSFF, rng));
        add2(p + "ffn_down_shexp.weight", tqllm::GGML_Q4_K, kSFF, kH, make_quant_bytes(tqllm::GGML_Q4_K, size_t(kSFF) * kH, rng));
        add3(p + "ffn_gate_exps.weight", tqllm::GGML_IQ4_NL, kH, kEFF, kEXP, make_quant_bytes(tqllm::GGML_IQ4_NL, size_t(kH) * kEFF * kEXP, rng));
        add3(p + "ffn_up_exps.weight", tqllm::GGML_IQ4_NL, kH, kEFF, kEXP, make_quant_bytes(tqllm::GGML_IQ4_NL, size_t(kH) * kEFF * kEXP, rng));
        add3(p + "ffn_down_exps.weight", tqllm::GGML_IQ4_NL, kEFF, kH, kEXP, make_quant_bytes(tqllm::GGML_IQ4_NL, size_t(kEFF) * kH * kEXP, rng));

        if (l == kTRUNK) {
            const std::string nx = p + "nextn.";
            add1(nx + "enorm.weight", tqllm::GGML_F32, kH, make_f32_bytes(kH, 1.f));
            add1(nx + "hnorm.weight", tqllm::GGML_F32, kH * kHC, make_f32_bytes(kH * kHC, 1.f));
            add2(nx + "eh_proj.weight", tqllm::GGML_Q4_K, 2 * kH, kH, make_quant_bytes(tqllm::GGML_Q4_K, size_t(2) * kH * kH, rng));
            add1(nx + "hc_head_norm.weight", tqllm::GGML_F32, kH * kHC, make_f32_bytes(kH * kHC, 1.f));
            add2(nx + "hc_head_down.weight", tqllm::GGML_BF16, kH * kHC, kHCLR, make_bf16_pattern(size_t(kH) * kHC * kHCLR, rng, 0.02f));
            add2(nx + "hc_head_up.weight", tqllm::GGML_BF16, kHCLR, kH * kHC, make_bf16_pattern(size_t(kHCLR) * kH * kHC, rng, 0.02f));
        }
    }

    const std::pair<const char *, uint32_t> u32_kv[] = {
        {"block_count", kBLOCKS}, {"nextn_predict_layers", 1}, {"embedding_length", kH},
        {"expert_count", kEXP}, {"expert_used_count", kTOPK}, {"expert_feed_forward_length", kEFF},
        {"expert_shared_feed_forward_length", kSFF}, {"hyper_connection.count", kHC},
        {"hyper_connection.low_rank", kHCLR}, {"ssm.group_count", kKH},
        {"ssm.time_step_rank", kVH}, {"ssm.state_size", kSD}, {"ssm.conv_kernel", kCK},
        {"ssm.inner_size", kVH * kSD}, {"attention.head_count", kAH},
        {"attention.head_count_kv", kAKVH}, {"attention.key_length", kAD},
        {"rope.dimension_count", kROPY}, {"rope.freq_base", 10000},
        {"attention.indexer.head_count", kIH}, {"attention.indexer.key_length", kID},
        {"attention.indexer.top_k", kITOP}, {"ple.conv_kernel", kCK},
        {"embedding_length_per_layer_input", kH}, {"ple.ngram_size", 2},
        {"ple.heads_per_ngram", 1}, {"ple.eos_token_id", 0}, {"ple.image_token_id", 0},
    };
    const uint64_t kv_count = 8 + std::size(u32_kv);

    std::vector<char> hdr = {'G', 'G', 'U', 'F'};
    put_pod<uint32_t>(hdr, 3);
    put_pod<uint64_t>(hdr, ts.size());
    put_pod<uint64_t>(hdr, kv_count);

    put_str(hdr, "general.architecture");
    put_pod<uint32_t>(hdr, 8);
    put_str(hdr, "qwen4exp");

    for (const auto & kv : u32_kv) {
        put_str(hdr, std::string("qwen4exp.") + kv.first);
        put_pod<uint32_t>(hdr, 4);
        put_pod<uint32_t>(hdr, kv.second);
    }

    put_str(hdr, "qwen4exp.attention.layer_norm_rms_epsilon");
    put_pod<uint32_t>(hdr, 6);
    put_pod<float>(hdr, 1e-6f);

    put_str(hdr, "qwen4exp.attention.compress_ratios");
    put_pod<uint32_t>(hdr, 9);
    put_pod<uint32_t>(hdr, 4);
    put_pod<uint64_t>(hdr, kBLOCKS);
    put_pod<uint32_t>(hdr, 0);
    put_pod<uint32_t>(hdr, 4);
    put_pod<uint32_t>(hdr, 4);

    auto put_u32_arr = [&](const std::string & key, std::initializer_list<uint32_t> vals) {
        put_str(hdr, key);
        put_pod<uint32_t>(hdr, 9);
        put_pod<uint32_t>(hdr, 4);
        put_pod<uint64_t>(hdr, vals.size());
        for (uint32_t v : vals) put_pod<uint32_t>(hdr, v);
    };
    put_u32_arr("qwen4exp.ple.layers", {0});
    put_u32_arr("qwen4exp.attention.recurrent_layers", {1, 0, 0});
    put_u32_arr("qwen4exp.ple.layer_multipliers", {3, 5});
    put_u32_arr("qwen4exp.ple.head_offsets", {0});
    put_u32_arr("qwen4exp.ple.head_vocab_sizes", {16});

    uint64_t offset = 0;
    for (const auto & t : ts) {
        put_str(hdr, t.name);
        put_pod<uint32_t>(hdr, uint32_t(t.ne.size()));
        for (uint64_t d : t.ne) put_pod<uint64_t>(hdr, d);
        put_pod<uint32_t>(hdr, t.type);
        put_pod<uint64_t>(hdr, offset);
        offset += uint64_t(t.data.size());
    }
    hdr.resize((hdr.size() + 31) / 32 * 32);

    std::ofstream out(path, std::ios::binary);
    if (!out.write(hdr.data(), std::streamsize(hdr.size()))) throw std::runtime_error("failed to write GGUF header");
    for (const auto & t : ts) {
        if (!out.write(t.data.data(), std::streamsize(t.data.size()))) throw std::runtime_error("failed to write GGUF tensor");
    }
}

void write_manifest(const std::string & path, const std::string & gguf, const std::string & pack,
                    int drafts = 0, int chunk = 16384) {
    std::ofstream out(path);
    out << "gguf=" << gguf << "\n";
    if (drafts > 0) out << "mtp=" << gguf << "\n";
    out << "experts=" << pack << "\n"
        << "slots=4\n"
        << "drafts=" << drafts << "\n"
        << "chunk=" << chunk << "\n";
    if (!out) throw std::runtime_error("failed to write manifest " + path);
}

std::vector<float> det_vals(size_t n, uint32_t seed, float amp) {
    std::vector<float> out(n);
    uint32_t s = seed * 0x9e3779b9u + 1u;
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        out[i] = (static_cast<float>(s & 0xffffu) / 32767.5f - 1.0f) * amp;
    }
    return out;
}

MongrelKvVerifiedPage make_verified_mhsp(
    uint32_t context,
    uint32_t n_pos,
    uint32_t seed,
    const std::string & tenant_id,
    uint64_t generation = 0u) {
    MhspTargetContract mc;
    mc.supports_mhsp = true;
    mc.context_length = context;
    mc.vocab_size = kVOC;
    mc.n_layers = kTRUNK;
    mc.n_gdn = 1u;
    mc.n_qsa = 1u;
    mc.qsa_kv_heads = kAKVH;
    mc.qsa_head_dim = kAD;
    mc.gdn_conv_dim = (2u * kKH + kVH) * kSD;
    mc.gdn_conv_kernel = kCK;
    mc.gdn_n_heads = kVH;
    mc.gdn_head_dim = kSD;
    mc.idx_head_dim = kID;
    mc.idx_pool_stride = 4u;
    mc.ple_conv_k = kCK;
    mc.ple_ngram = 2u;
    mc.ple_dim = kH * kHC;
    mc.layer_types = {1u, 2u};
    mc.slot_indices = {0u, 1u};

    MhspHydrationPlan plan;
    plan.n_pos = n_pos;
    plan.tmax = context;
    plan.tok_hist.resize(n_pos);
    for (uint32_t i = 0; i < n_pos; ++i) plan.tok_hist[i] = 10u + ((seed + i * 7u) % 1000u);
    plan.has_ple = true;
    plan.ple_index = 0u;
    plan.ple_conv = det_vals(size_t(kCK - 1u) * 2u * size_t(kH * kHC), seed + 1u, 0.25f);

    MhspStagedLayer gdn;
    gdn.layer_id = 0u;
    gdn.layer_type = 1u;
    gdn.conv_state = det_vals(size_t(kCK - 1u) * mc.gdn_conv_dim, seed + 2u, 0.2f);
    gdn.gdn_state = det_vals(size_t(kVH) * kSD * kSD, seed + 3u, 0.15f);

    MhspStagedLayer qsa;
    qsa.layer_id = 1u;
    qsa.layer_type = 2u;
    const size_t kv_el = size_t(n_pos) * kAKVH * kAD;
    qsa.k_f32 = det_vals(kv_el, seed + 4u, 0.3f);
    qsa.v_f32 = det_vals(kv_el, seed + 5u, 0.3f);
    qsa.has_indexer = true;
    qsa.idx_ring_len = n_pos;
    qsa.idx_ring_linearized = det_vals(size_t(n_pos) * kID, seed + 6u, 0.2f);
    qsa.idx_n_pooled = n_pos / 4u;
    qsa.idx_pooled = det_vals(size_t(qsa.idx_n_pooled) * kID, seed + 7u, 0.2f);

    plan.layers.push_back(std::move(gdn));
    plan.layers.push_back(std::move(qsa));

    std::vector<uint8_t> wire;
    const auto enc = encode_mhsp_page(plan, mc, kH, kHC, kKH, kSD, /*kv_type=*/0u, /*rec_quant=*/0u, wire);
    check(enc.ok() && !wire.empty(), "encode_mhsp_page failed: " + enc.message);

    MongrelKvConfig cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;
    MongrelKvLoadRequest req;
    req.has_inline_page = true;
    req.inline_page_bytes = wire;
    req.tenant_id = tenant_id;
    MongrelKvVerifiedPage vp;
    const auto lerr = load_and_verify_mongrel_kv(cfg, req, vp);
    check(lerr.ok(), "load_and_verify_mongrel_kv MHSP failed: " + lerr.message);
    vp.cache_generation = generation;
    return vp;
}

std::vector<uint32_t> run_decode(
    FlashNextEngine & eng, const std::vector<uint32_t> & prompt, uint32_t count,
    int drafts, float temp = 0.0f, uint64_t seed = 1u, uint64_t * stats_out = nullptr) {
    eng.select_slot(0);
    eng.set_sampling(temp, temp > 0.0f ? 0.95f : 1.0f, temp > 0.0f ? 40 : 0, seed);
    eng.spec_begin(prompt, count, drafts);
    while (eng.spec_advance()) {}
    return eng.spec_finish(stats_out);
}

std::vector<uint32_t> run_greedy(FlashNextEngine & eng, const std::vector<uint32_t> & prompt, uint32_t count) {
    return run_decode(eng, prompt, count, 0);
}

void run_mode_suite(const std::string & manifest, bool exact_mode) {
    const std::string tag = exact_mode ? "[exact=on] " : "[exact=off] ";
    constexpr uint32_t kCtx = 2048u;
    FnConfig opts;
    opts.exact = exact_mode;
    opts.prompt_cache = false;

    FlashNextEngine eng(manifest, kCtx, 1, opts);
    auto * mk = eng.mongrel_kv_injector();
    check(mk != nullptr, tag + "FlashNextEngine must expose MongrelKvInjector");
    if (!mk) return;

    // 1. Baseline planned prompt (T = 320 >= 256 so planner runs) with EMPTY GPU cache.
    std::vector<uint32_t> long_prompt(320u);
    for (size_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = 50u + static_cast<uint32_t>((i * 13u) % 4000u);
    const auto out_clean = run_greedy(eng, long_prompt, 4u);
    const auto diag_clean = eng.last_plan_diag();
    check(diag_clean.planned && diag_clean.from_budget && diag_clean.room > 0u && diag_clean.chunk >= 256,
          tag + "clean prompt must run planner with from_budget=true");
    check(diag_clean.raw_plan_need > diag_clean.ledger_plan_need + (size_t(256) << 20),
          tag + "raw chunk-sized plan need must exceed sized ledger need by >256 MiB (raw=" +
              std::to_string(diag_clean.raw_plan_need >> 20) + " MiB, sized=" +
              std::to_string(diag_clean.ledger_plan_need >> 20) + " MiB)");

    // 2. Cold MHSP inject -> warm GPU cache hit (exact stats + bit-exact decode parity),
    //    plus cache_generation == 0 bypass (never looks up or inserts into GPU cache).
    const auto page0 = make_verified_mhsp(kCtx, 16u, 500u, "fn-t0", 1u);
    const std::vector<uint32_t> suffix = {120u, 240u, 360u, 480u};
    const auto st0 = mk->mongrel_kv_gpu_cache_stats();
    check(st0.hits == 0u && st0.misses == 0u && st0.entries == 0u && st0.bytes == 0u,
          tag + "expected empty initial GPU cache");

    {
        auto page_gen0 = page0;
        page_gen0.cache_generation = 0u;
        check(mk->inject_mongrel_kv(0, page_gen0).empty(), tag + "gen0 MHSP inject 1 failed");
        const auto out_g0_1 = run_greedy(eng, suffix, 4u);
        mk->clear_mongrel_kv(0);
        check(mk->inject_mongrel_kv(0, page_gen0).empty(), tag + "gen0 MHSP inject 2 failed");
        const auto out_g0_2 = run_greedy(eng, suffix, 4u);
        check(out_g0_2 == out_g0_1, tag + "gen0 MHSP repeat output mismatch");
        mk->clear_mongrel_kv(0);
        const auto st_g0 = mk->mongrel_kv_gpu_cache_stats();
        check(st_g0.hits == 0u && st_g0.misses == 0u && st_g0.entries == 0u &&
              st_g0.bytes == 0u && st_g0.evictions == 0u,
              tag + "cache_generation == 0 must skip Flash-Next GPU cache lookup and insert");
    }

    check(mk->inject_mongrel_kv(0, page0).empty(), tag + "cold MHSP inject failed");
    const auto st1 = mk->mongrel_kv_gpu_cache_stats();
    check(st1.misses == 1u && st1.hits == 0u && st1.entries == 1u && st1.bytes > 0u,
          tag + "cold MHSP inject must record miss=1, hit=0, entries=1, bytes>0");
    const size_t entry_bytes = st1.bytes;
    const auto out_cold = run_greedy(eng, suffix, 4u);
    mk->clear_mongrel_kv(0);

    check(mk->inject_mongrel_kv(0, page0).empty(), tag + "warm MHSP re-inject failed");
    const auto st2 = mk->mongrel_kv_gpu_cache_stats();
    check(st2.hits == 1u && st2.misses == 1u && st2.entries == 1u && st2.bytes == entry_bytes,
          tag + "warm MHSP re-inject must hit GPU cache");
    const auto out_warm = run_greedy(eng, suffix, 4u);
    check(out_warm == out_cold, tag + "warm MHSP cache hit must match cold inject output bit-for-bit");
    mk->clear_mongrel_kv(0);

    // cache_generation == 0 with a resident gen>=1 entry must neither hit nor evict it.
    {
        auto page_gen0 = page0;
        page_gen0.cache_generation = 0u;
        check(mk->inject_mongrel_kv(0, page_gen0).empty(), tag + "gen0 inject with warm cache failed");
        check(run_greedy(eng, suffix, 4u) == out_cold, tag + "gen0 output must match cold baseline");
        mk->clear_mongrel_kv(0);
        const auto st_g0_warm = mk->mongrel_kv_gpu_cache_stats();
        check(st_g0_warm.hits == st2.hits && st_g0_warm.misses == st2.misses &&
              st_g0_warm.entries == st2.entries && st_g0_warm.bytes == st2.bytes &&
              st_g0_warm.evictions == st2.evictions,
              tag + "gen0 inject must leave resident gen>=1 GPU cache untouched and never hit");
    }

    // 3. Planner invariance with POPULATED GPU cache (must choose identical from_budget, room, chunk, block).
    const auto out_with_cache = run_greedy(eng, long_prompt, 4u);
    const auto diag_with_cache = eng.last_plan_diag();
    check(diag_with_cache.planned == diag_clean.planned &&
          diag_with_cache.from_budget == diag_clean.from_budget &&
          diag_with_cache.room == diag_clean.room &&
          diag_with_cache.chunk == diag_clean.chunk &&
          diag_with_cache.block == diag_clean.block,
          tag + "populated GPU cache must keep planned (from_budget, room, chunk, block) invariant");
    check(out_with_cache == out_clean, tag + "populated GPU cache must preserve exact normal prompt output");

    // 4. Sized-plan preservation test: free VRAM covers the sized ledger plan (ledger_plan.need)
    //    but NOT the raw pre-sizing chunk plan (raw_plan_need). Both a same-request MHSP inject +
    //    planned 320-token suffix prefill AND a normal planned prefill must preserve cached entries
    //    (entries > 0, zero evictions) instead of wiping the cache against raw plan.need.
    {
        std::vector<MongrelKvVerifiedPage> fill_pages;
        for (uint32_t i = 0; i < 4u; ++i) {
            fill_pages.push_back(make_verified_mhsp(kCtx, 16u, 700u + i * 19u, "fn-fill-" + std::to_string(i), 1u));
            check(mk->inject_mongrel_kv(0, fill_pages.back()).empty(), tag + "fill cache inject failed");
            mk->clear_mongrel_kv(0);
        }
        const auto page_same_req = make_verified_mhsp(kCtx, 16u, 777u, "fn-same-req", 1u);
        const auto st_pre_mid = mk->mongrel_kv_gpu_cache_stats();
        check(st_pre_mid.entries >= 4u && st_pre_mid.bytes >= 4u * entry_bytes,
              tag + "expected >=4 cached MHSP entries before sized-plan preservation test");

        // Warm S().model_ for reuse_model with a distinct prompt before tightening VramBudget so
        // 4a does not hit the prompt cache and runs a full 320-token planned prefill.
        std::vector<uint32_t> warm_prompt(320u);
        for (size_t i = 0; i < warm_prompt.size(); ++i) {
            warm_prompt[i] = 101u + static_cast<uint32_t>((i * 17u) % 4000u);
        }
        (void) run_greedy(eng, warm_prompt, 4u);

        // Pick a simulated free-VRAM window comfortably above sized ledger_plan_need and strictly below
        // raw_plan_need (in exact=on raw_plan_need stays at chunk=16384 ~3.2 GiB so even default 1 GiB
        // min_free_bytes headroom permits fresh cold insert inside the budget; in exact=off prefill_choice
        // steps chunk to min_chunk=2048 ~1.1 GiB so ~704 MiB sits cleanly between sized ~300 MiB and raw ~1.1 GiB).
        const size_t mid_free = exact_mode
            ? std::max(diag_clean.ledger_plan_need + (size_t(1088) << 20),
                       (diag_clean.ledger_plan_need + diag_clean.raw_plan_need) / 2u)
            : (diag_clean.ledger_plan_need + (size_t(320) << 20));
        check(mid_free > diag_clean.ledger_plan_need && mid_free < diag_clean.raw_plan_need,
              tag + "mid_free must lie strictly between sized ledger need and raw chunk need");

        const size_t used_now = tqllm::process_vram_bytes();
        tqllm::VramBudget mid_budget(used_now + mid_free);
        const size_t free_under_budget = tqllm::device_free_bytes();

        // 4a. Normal planned prefill under mid_budget: must preserve all cached entries.
        const auto st_before_norm = mk->mongrel_kv_gpu_cache_stats();
        const auto out_mid = run_greedy(eng, long_prompt, 4u);
        const auto diag_mid = eng.last_plan_diag();
        const auto st_after_norm = mk->mongrel_kv_gpu_cache_stats();
        check(diag_mid.planned &&
              diag_mid.ledger_plan_need <= free_under_budget &&
              diag_mid.raw_plan_need > free_under_budget,
              tag + "4a free VRAM must cover sized ledger plan (" +
                  std::to_string(diag_mid.ledger_plan_need >> 20) + " MiB) but not raw plan (" +
                  std::to_string(diag_mid.raw_plan_need >> 20) + " MiB) at free=" +
                  std::to_string(free_under_budget >> 20) + " MiB");
        check(st_after_norm.entries > 0u &&
              st_after_norm.entries == st_before_norm.entries &&
              st_after_norm.evictions == st_before_norm.evictions,
              tag + "4a sized-plan prefill must preserve GPU cache entries (zero evictions)");
        check(out_mid == out_clean, tag + "4a mid-VRAM normal prompt output mismatch");
        if (exact_mode) {
            check(diag_mid.from_budget == diag_clean.from_budget &&
                  diag_mid.room == diag_clean.room &&
                  diag_mid.chunk == diag_clean.chunk &&
                  diag_mid.block == diag_clean.block,
                  tag + "4a exact single-slot mode must preserve (from_budget, room, chunk, block)");
        }

        // 4b. Same-request MHSP inject + planned 320-token suffix prefill under mid_budget:
        //     the cache entry just populated by inject_mongrel_kv must survive the request's own prefill
        //     and hit on the next request.
        if (!exact_mode) {
            mk->set_mongrel_kv_gpu_cache_limits({kMongrelKvGpuCacheMaxEntries, kMongrelKvGpuCacheMaxBytes, size_t(128) << 20});
        }
        check(mk->inject_mongrel_kv(0, page_same_req).empty(), tag + "4b cold MHSP inject under mid_budget failed");
        const auto st_after_inj = mk->mongrel_kv_gpu_cache_stats();
        check(st_after_inj.entries > st_after_norm.entries,
              tag + "4b cold MHSP inject under mid_budget must populate GPU cache");
        const size_t free_before_mk_pf = tqllm::device_free_bytes();
        const auto out_mk_pf = run_greedy(eng, long_prompt, 4u);
        const auto diag_mk_pf = eng.last_plan_diag();
        const auto st_after_mk_pf = mk->mongrel_kv_gpu_cache_stats();
        check(diag_mk_pf.planned &&
              diag_mk_pf.ledger_plan_need <= free_before_mk_pf &&
              diag_mk_pf.raw_plan_need > free_before_mk_pf,
              tag + "4b MHSP suffix prefill free VRAM must lie between sized ledger need (" +
                  std::to_string(diag_mk_pf.ledger_plan_need >> 20) + " MiB) and raw plan need (" +
                  std::to_string(diag_mk_pf.raw_plan_need >> 20) + " MiB) at free=" +
                  std::to_string(free_before_mk_pf >> 20) + " MiB");
        check(st_after_mk_pf.entries > 0u &&
              st_after_mk_pf.entries == st_after_inj.entries &&
              st_after_mk_pf.evictions == st_after_inj.evictions,
              tag + "4b same-request MHSP prefill must not wipe the cache entry just populated by inject_mongrel_kv");
        mk->clear_mongrel_kv(0);

        check(mk->inject_mongrel_kv(0, page_same_req).empty(), tag + "4b warm re-inject after planned prefill failed");
        const auto st_rehit = mk->mongrel_kv_gpu_cache_stats();
        check(st_rehit.hits == st_after_mk_pf.hits + 1u && st_rehit.misses == st_after_mk_pf.misses,
              tag + "4b page_same_req must hit warm GPU cache immediately after its own planned prefill");
        check(run_greedy(eng, long_prompt, 4u) == out_mk_pf,
              tag + "4b warm re-inject planned suffix output must match cold run");
        mk->clear_mongrel_kv(0);
        mk->set_mongrel_kv_gpu_cache_limits(MongrelKvGpuCacheLimits{});
    }

    if (exact_mode) return;  // Remaining cache/fault/eviction checks are mode-independent; run once in default mode.

    // 4c. make_prefill_room(short_bytes) partial LRU eviction:
    //     a small shortfall (< total cached bytes) must evict only the LRU entries needed to cover
    //     short_bytes, leaving hot MRU entries resident and hittable.
    {
        mk->set_mongrel_kv_gpu_cache_limits({4u, kMongrelKvGpuCacheMaxBytes, 0u});
        std::vector<MongrelKvVerifiedPage> lru_pages;
        for (uint32_t i = 0; i < 4u; ++i) {
            lru_pages.push_back(make_verified_mhsp(kCtx, 16u, 810u + i * 29u, "fn-lru-" + std::to_string(i), 1u));
            check(mk->inject_mongrel_kv(0, lru_pages.back()).empty(), tag + "4c partial-LRU fill inject failed");
            mk->clear_mongrel_kv(0);
        }
        // Cache now holds [lru_pages[3] (MRU), lru_pages[2], lru_pages[1], lru_pages[0] (LRU)].
        const auto st_p0 = mk->mongrel_kv_gpu_cache_stats();
        check(st_p0.entries == 4u && st_p0.bytes == 4u * entry_bytes,
              tag + "4c expected 4 entries before partial make_prefill_room");

        eng.make_prefill_room(entry_bytes);
        const auto st_p1 = mk->mongrel_kv_gpu_cache_stats();
        check(st_p1.entries == 3u && st_p1.bytes == 3u * entry_bytes &&
              st_p1.evictions == st_p0.evictions + 1u,
              tag + "4c make_prefill_room(entry_bytes) must evict exactly 1 LRU entry and leave 3 resident");

        // MRU entry lru_pages[3] must still hit.
        check(mk->inject_mongrel_kv(0, lru_pages[3]).empty(), tag + "4c MRU re-inject failed");
        mk->clear_mongrel_kv(0);
        const auto st_p2 = mk->mongrel_kv_gpu_cache_stats();
        check(st_p2.hits == st_p1.hits + 1u && st_p2.misses == st_p1.misses,
              tag + "4c MRU entry must remain resident and hit after partial make_prefill_room");

        // Evicted LRU entry lru_pages[0] must miss (and re-insert, bringing entries back to 4).
        check(mk->inject_mongrel_kv(0, lru_pages[0]).empty(), tag + "4c evicted LRU re-inject failed");
        mk->clear_mongrel_kv(0);
        const auto st_p3 = mk->mongrel_kv_gpu_cache_stats();
        check(st_p3.misses == st_p2.misses + 1u && st_p3.entries == 4u,
              tag + "4c evicted LRU entry must miss on re-inject");

        // Shortfall of (2 * entry_bytes - 1) must evict exactly 2 LRU entries and leave 2 resident.
        eng.make_prefill_room(2u * entry_bytes - 1u);
        const auto st_p4 = mk->mongrel_kv_gpu_cache_stats();
        check(st_p4.entries == 2u && st_p4.bytes == 2u * entry_bytes &&
              st_p4.evictions == st_p3.evictions + 2u,
              tag + "4c make_prefill_room(2*entry_bytes - 1) must evict 2 LRU entries and leave 2 resident");
        mk->set_mongrel_kv_gpu_cache_limits(MongrelKvGpuCacheLimits{});
    }

    // 5. Hit-failure eviction + fallback to normal miss hydration (fault=2):
    //    Must NOT leave failing entry wedged at MRU head; must evict, fall back to miss hydration, and succeed.
    {
        check(mk->inject_mongrel_kv(0, page0).empty(), tag + "warm-up before hit-fault failed");
        mk->clear_mongrel_kv(0);
        const auto st_w = mk->mongrel_kv_gpu_cache_stats();
        check(st_w.entries >= 1u, tag + "expected warm entry before hit-fault");

        mk->inject_mongrel_kv_test_fault(2);
        const std::string fberr = mk->inject_mongrel_kv(0, page0);
        check(fberr.empty(), tag + "hit-failure fallback must succeed via miss hydration, got: " + fberr);
        const auto st_fb = mk->mongrel_kv_gpu_cache_stats();
        check(st_fb.hit_fallbacks == st_w.hit_fallbacks + 1u &&
              st_fb.evictions >= st_w.evictions + 1u &&
              st_fb.misses == st_w.misses + 1u &&
              st_fb.rollbacks == st_w.rollbacks + 1u,
              tag + "hit fault must evict failing MRU entry, record fallback/rollback, and run miss hydration");
        const auto out_fb = run_greedy(eng, suffix, 4u);
        check(out_fb == out_cold, tag + "hit-failure fallback output must match cold baseline");
        mk->clear_mongrel_kv(0);

        // Next request for the same page must work cleanly (not wedged).
        check(mk->inject_mongrel_kv(0, page0).empty(), tag + "post-fallback re-inject failed");
        check(run_greedy(eng, suffix, 4u) == out_cold, tag + "post-fallback output mismatch");
        mk->clear_mongrel_kv(0);
    }

    // 6. Tamper rejection, generation invalidation, entry/byte caps, headroom guard, and F2 upload rollback (fault=1).
    {
        MongrelKvVerifiedPage tampered = page0;
        if (tampered.page_bytes.empty() && tampered.shared_page_bytes) {
            tampered.page_bytes = *tampered.shared_page_bytes;
        }
        tampered.shared_page_bytes.reset();
        tampered.immutable_verified = false;
        tampered.page_bytes.back() ^= 0xA5u;
        const auto st_t0 = mk->mongrel_kv_gpu_cache_stats();
        const std::string terr = mk->inject_mongrel_kv(0, tampered);
        check(!terr.empty() && terr.find("mongrel_kv_security_error") != std::string::npos,
              tag + "tampered warm MHSP hit must fail closed, got: " + terr);
        check(mk->mongrel_kv_gpu_cache_stats().hits == st_t0.hits,
              tag + "tampered warm MHSP hit must not increment hits");

        auto page_g2 = page0;
        page_g2.cache_generation = 2u;
        const auto st_g0 = mk->mongrel_kv_gpu_cache_stats();
        check(mk->inject_mongrel_kv(0, page_g2).empty(), tag + "gen2 inject failed");
        mk->clear_mongrel_kv(0);
        const auto st_g1 = mk->mongrel_kv_gpu_cache_stats();
        check(st_g1.evictions >= st_g0.evictions + 1u && st_g1.misses == st_g0.misses + 1u && st_g1.entries == 1u,
              tag + "generation bump must evict stale Flash-Next GPU cache entries");

        // Entry cap (max_entries=2) + byte cap oversized refusal + headroom guard
        mk->set_mongrel_kv_gpu_cache_limits({2u, kMongrelKvGpuCacheMaxBytes, 0u});
        std::vector<MongrelKvVerifiedPage> extra;
        for (uint32_t i = 0; i < 3u; ++i) {
            extra.push_back(make_verified_mhsp(kCtx, 16u, 900u + i * 23u, "fn-ev-" + std::to_string(i), 2u));
            check(mk->inject_mongrel_kv(0, extra.back()).empty(), tag + "entry-cap inject failed");
            mk->clear_mongrel_kv(0);
        }
        check(mk->mongrel_kv_gpu_cache_stats().entries == 2u &&
              mk->mongrel_kv_gpu_cache_stats().bytes == 2u * entry_bytes,
              tag + "max_entries=2 must bound Flash-Next cache to 2 entries");

        mk->set_mongrel_kv_gpu_cache_limits({8u, entry_bytes - 1u, 0u});
        check(mk->inject_mongrel_kv(0, extra[0]).empty(), tag + "oversized inject failed");
        mk->clear_mongrel_kv(0);
        check(mk->mongrel_kv_gpu_cache_stats().entries == 0u && mk->mongrel_kv_gpu_cache_stats().bytes == 0u,
              tag + "page exceeding max_bytes must not populate Flash-Next GPU cache");

        mk->set_mongrel_kv_gpu_cache_limits({8u, kMongrelKvGpuCacheMaxBytes, std::numeric_limits<size_t>::max() / 2u});
        const auto st_h0 = mk->mongrel_kv_gpu_cache_stats();
        check(mk->inject_mongrel_kv(0, extra[0]).empty(), tag + "headroom-skipped inject failed");
        mk->clear_mongrel_kv(0);
        const auto st_h1 = mk->mongrel_kv_gpu_cache_stats();
        check(st_h1.entries == 0u && st_h1.headroom_skips == st_h0.headroom_skips + 1u,
              tag + "headroom guard must skip Flash-Next GPU cache population");

        // F2 upload rollback (fault=1): fails closed, disarms slot, and subsequent normal prompt matches baseline.
        mk->set_mongrel_kv_gpu_cache_limits(MongrelKvGpuCacheLimits{});
        const auto st_rb0 = mk->mongrel_kv_gpu_cache_stats();
        mk->inject_mongrel_kv_test_fault(1);
        const std::string rberr = mk->inject_mongrel_kv(0, extra[1]);
        check(!rberr.empty(), tag + "upload fault must return non-empty error");
        check(mk->mongrel_kv_gpu_cache_stats().rollbacks == st_rb0.rollbacks + 1u,
              tag + "upload fault must increment rollbacks");
        check(run_greedy(eng, long_prompt, 4u) == out_clean,
              tag + "post-rollback normal prompt must match clean baseline");
    }

    check(stream_healthy(), tag + "CUDA device healthy");
}

std::vector<uint32_t> run_decode_prefix(
    FlashNextEngine & eng, const std::vector<uint32_t> & prompt, uint32_t count,
    uint32_t stop_after, int drafts, float temp = 0.0f, uint64_t seed = 1u, uint64_t * stats_out = nullptr) {
    eng.select_slot(0);
    eng.set_sampling(temp, temp > 0.0f ? 0.95f : 1.0f, temp > 0.0f ? 40 : 0, seed);
    eng.spec_begin(prompt, count, drafts);
    while (eng.spec_tokens(0).size() < stop_after && eng.spec_advance()) {}
    eng.spec_stop();
    return eng.spec_finish(stats_out);
}

void run_mtp_suite(const std::string & manifest_mtp, const std::string & manifest_mtp_c64,
                   const std::string & manifest_mtp_c256, bool exact_mode) {
    const std::string tag = exact_mode ? "[mtp exact=on] " : "[mtp exact=off] ";
    constexpr uint32_t kCtx = 2048u;
    FnConfig opts;
    opts.exact = exact_mode;
    opts.prompt_cache = false;

    const auto page0 = make_verified_mhsp(kCtx, 16u, 520u, "fn-mtp-t0", 1u);
    const std::vector<uint32_t> suffix_t1 = {120u};
    const std::vector<uint32_t> suffix_t4 = {120u, 240u, 360u, 480u};
    std::vector<uint32_t> suffix_t320(320u);
    for (size_t i = 0; i < suffix_t320.size(); ++i) {
        suffix_t320[i] = 50u + static_cast<uint32_t>((i * 13u) % 4000u);
    }

    std::vector<uint32_t> out_t4_plain;
    {
        FlashNextEngine eng(manifest_mtp, kCtx, 1, opts);
        auto * mk = eng.mongrel_kv_injector();
        check(mk != nullptr, tag + "FlashNextEngine must expose MongrelKvInjector");
        if (!mk) return;
        check(eng.has_drafter() && eng.native_mtp(), tag + "single-slot MTP engine must expose native_mtp()");

        // 1. Baseline non-MHSP requests with MTP enabled (empty GPU cache).
        uint64_t st_base[5] = {};
        const auto out_normal_base = run_decode(eng, suffix_t4, 8u, 3, 0.0f, 1u, st_base);
        check(out_normal_base.size() == 8u && st_base[1] > 0u,
              tag + "baseline non-MHSP MTP request must draft tokens");
        const auto out_long_clean = run_decode(eng, suffix_t320, 4u, 3);
        const auto diag_long_clean = eng.last_plan_diag();
        check(diag_long_clean.planned && diag_long_clean.from_budget && diag_long_clean.chunk >= 256,
              tag + "clean MTP long prompt must run planner with from_budget=true");

        // 2. 1-token suffix (T == 1): plain (drafts=0) vs opt-in native MTP (drafts=3) bit-exact parity.
        {
            uint64_t st_plain[5] = {}, st_mtp[5] = {};
            check(mk->inject_mongrel_kv(0, page0).empty(), tag + "T=1 plain MHSP inject failed");
            check(eng.native_mtp(), tag + "single-slot active MHSP with MTP cache must report native_mtp()==true");
            const auto out_plain = run_decode(eng, suffix_t1, 8u, 0, 0.0f, 1u, st_plain);
            mk->clear_mongrel_kv(0);
            check(st_plain[1] == 0u, tag + "T=1 drafts=0 must not draft (offered=" + std::to_string(st_plain[1]) + ")");

            check(mk->inject_mongrel_kv(0, page0).empty(), tag + "T=1 MTP warm MHSP inject failed");
            const auto out_mtp = run_decode(eng, suffix_t1, 8u, 3, 0.0f, 1u, st_mtp);
            mk->clear_mongrel_kv(0);
            check(st_mtp[1] > 0u, tag + "T=1 drafts=3 must run native MTP drafting");
            check(out_mtp == out_plain, tag + "T=1 MHSP native MTP output must match plain MHSP bit-for-bit");
        }

        // 3. Short suffix (T == 4): warm GPU cache hit + cache_generation==0 bypass + sampled decode.
        {
            uint64_t st_plain[5] = {}, st_mtp[5] = {};
            check(mk->inject_mongrel_kv(0, page0).empty(), tag + "T=4 plain MHSP inject failed");
            out_t4_plain = run_decode(eng, suffix_t4, 10u, 0, 0.0f, 1u, st_plain);
            mk->clear_mongrel_kv(0);
            check(st_plain[1] == 0u, tag + "T=4 drafts=0 must not draft");

            const auto gc0 = mk->mongrel_kv_gpu_cache_stats();
            check(mk->inject_mongrel_kv(0, page0).empty(), tag + "T=4 warm MTP MHSP inject failed");
            const auto gc1 = mk->mongrel_kv_gpu_cache_stats();
            check(gc1.hits == gc0.hits + 1u, tag + "T=4 warm MHSP inject must hit GPU cache");
            const auto out_mtp = run_decode(eng, suffix_t4, 10u, 3, 0.0f, 1u, st_mtp);
            mk->clear_mongrel_kv(0);
            check(st_mtp[1] > 0u, tag + "T=4 warm MHSP drafts=3 must draft tokens");
            check(out_mtp == out_t4_plain, tag + "T=4 warm MHSP native MTP must match plain MHSP bit-for-bit");

            // cache_generation == 0 bypass with MTP enabled: must draft, match plain, and leave GPU cache stats unchanged.
            auto page_gen0 = page0;
            page_gen0.cache_generation = 0u;
            uint64_t st_g0[5] = {};
            check(mk->inject_mongrel_kv(0, page_gen0).empty(), tag + "T=4 gen0 MTP MHSP inject failed");
            const auto out_g0 = run_decode(eng, suffix_t4, 10u, 3, 0.0f, 1u, st_g0);
            mk->clear_mongrel_kv(0);
            const auto gc2 = mk->mongrel_kv_gpu_cache_stats();
            check(st_g0[1] > 0u && out_g0 == out_t4_plain,
                  tag + "T=4 gen0 MHSP native MTP must draft and match plain bit-for-bit");
            check(gc2.hits == gc1.hits && gc2.misses == gc1.misses &&
                  gc2.entries == gc1.entries && gc2.bytes == gc1.bytes && gc2.evictions == gc1.evictions,
                  tag + "T=4 gen0 MHSP+MTP must leave GPU cache untouched");

            // Deterministic sampled decode (coupled Gumbel): drafts=3 must draft and match drafts=0 exactly.
            uint64_t st_sp[5] = {}, st_sm[5] = {};
            check(mk->inject_mongrel_kv(0, page0).empty(), tag + "T=4 sampled plain MHSP inject failed");
            const auto out_sp = run_decode(eng, suffix_t4, 8u, 0, 0.8f, 42u, st_sp);
            mk->clear_mongrel_kv(0);
            check(mk->inject_mongrel_kv(0, page0).empty(), tag + "T=4 sampled MTP MHSP inject failed");
            const auto out_sm = run_decode(eng, suffix_t4, 8u, 3, 0.8f, 42u, st_sm);
            mk->clear_mongrel_kv(0);
            check(st_sp[1] == 0u && st_sm[1] > 0u, tag + "T=4 sampled MHSP MTP must draft tokens");
            check(out_sm == out_sp, tag + "T=4 sampled MHSP native MTP must match coupled target sequence");
        }

        // 4. Long planned layer-major suffix (T == 320 >= 256, kv_inline == true) + planner invariance with MTP loaded.
        {
            const auto out_long_cached = run_decode(eng, suffix_t320, 4u, 3);
            const auto diag_long_cached = eng.last_plan_diag();
            check(diag_long_cached.planned == diag_long_clean.planned &&
                  diag_long_cached.from_budget == diag_long_clean.from_budget &&
                  diag_long_cached.room == diag_long_clean.room &&
                  diag_long_cached.chunk == diag_long_clean.chunk &&
                  diag_long_cached.block == diag_long_clean.block,
                  tag + "populated GPU cache with MTP loaded must keep planner (from_budget, room, chunk, block) invariant");
            check(out_long_cached == out_long_clean,
                  tag + "populated GPU cache with MTP loaded must preserve normal long prompt output");

            uint64_t st_plain[5] = {}, st_mtp[5] = {};
            check(mk->inject_mongrel_kv(0, page0).empty(), tag + "T=320 plain MHSP inject failed");
            const auto out_plain = run_decode(eng, suffix_t320, 8u, 0, 0.0f, 1u, st_plain);
            mk->clear_mongrel_kv(0);

            check(mk->inject_mongrel_kv(0, page0).empty(), tag + "T=320 MTP MHSP inject failed");
            const auto out_mtp = run_decode(eng, suffix_t320, 8u, 3, 0.0f, 1u, st_mtp);
            const auto diag = eng.last_plan_diag();
            mk->clear_mongrel_kv(0);
            check(diag.planned && st_mtp[1] > 0u, tag + "T=320 MHSP MTP must run planner and draft tokens");
            check(out_mtp == out_plain, tag + "T=320 kv_inline MHSP native MTP must match plain bit-for-bit");
        }

        // 5. Mid-decode spec_abort(0) + clear_mongrel_kv(0) drains async MTP cleanly and recovers baseline.
        {
            check(mk->inject_mongrel_kv(0, page0).empty(), tag + "abort test MHSP inject failed");
            eng.select_slot(0);
            eng.set_sampling(0.0f, 1.0f, 0, 1u);
            eng.spec_begin(suffix_t4, 16u, 3);
            (void) eng.spec_advance();
            eng.spec_abort(0);
            mk->clear_mongrel_kv(0);
            check(stream_healthy(), tag + "CUDA device must stay healthy after mid-decode MHSP+MTP spec_abort");

            // Follow-up non-MHSP request must match baseline bit-for-bit with zero stale MHSP state.
            uint64_t st_after[5] = {};
            const auto out_after = run_decode(eng, suffix_t4, 8u, 3, 0.0f, 1u, st_after);
            check(st_after[1] > 0u && out_after == out_normal_base,
                  tag + "post-abort non-MHSP request must match clean baseline bit-for-bit");
        }
    }

    // 6. Multi-chunk host-residual suffix (chunk=64 < 256, n_pos=128 > T=96 > chunk -> host_res=true, kv_inline=false):
    //    exercises f_.res_host sized to T*W with (b - P0) / (q - P0) relative indexing where P0 > T.
    {
        const auto page_p128 = make_verified_mhsp(kCtx, 128u, 610u, "fn-mtp-p128", 1u);
        FnConfig opts_c64 = opts;
        opts_c64.tune.chunk = 64;
        opts_c64.tune.chunk_set = true;
        FlashNextEngine eng_c64(manifest_mtp_c64, kCtx, 1, opts_c64);
        auto * mk64 = eng_c64.mongrel_kv_injector();
        check(mk64 != nullptr, tag + "chunk=64 engine must expose MongrelKvInjector");
        if (mk64) {
            std::vector<uint32_t> suffix_t96(96u);
            for (size_t i = 0; i < suffix_t96.size(); ++i) {
                suffix_t96[i] = 70u + static_cast<uint32_t>((i * 19u) % 4000u);
            }
            uint64_t st_p64[5] = {}, st_m64[5] = {};
            check(mk64->inject_mongrel_kv(0, page_p128).empty(), tag + "chunk=64 plain MHSP inject failed");
            const auto out_p64 = run_decode(eng_c64, suffix_t96, 8u, 0, 0.0f, 1u, st_p64);
            mk64->clear_mongrel_kv(0);

            check(mk64->inject_mongrel_kv(0, page_p128).empty(), tag + "chunk=64 MTP MHSP inject failed");
            const auto out_m64 = run_decode(eng_c64, suffix_t96, 8u, 3, 0.0f, 1u, st_m64);
            mk64->clear_mongrel_kv(0);
            check(st_p64[1] == 0u && st_m64[1] > 0u,
                  tag + "chunk=64 host_res MHSP MTP must draft tokens");
            check(out_m64 == out_p64,
                  tag + "chunk=64 host_res MHSP native MTP must match plain bit-for-bit");
        }
    }

    // 6b. Multi-chunk layer-major inline suffix (chunk=256, T=320 > chunk -> host_res && kv_inline, no res_host):
    //     exercises per-chunk mtp_kv_prefill + final mtp_batch({out_[0]}, last_res) across both gpu_embd and
    //     host prompt_emb (indexed relative to P0, including P0=512 > T=320).
    {
        const auto page_p128 = make_verified_mhsp(kCtx, 128u, 620u, "fn-mtp-c256-p128", 1u);
        const auto page_p512 = make_verified_mhsp(kCtx, 512u, 625u, "fn-mtp-c256-p512", 1u);
        FnConfig opts_c256 = opts;
        opts_c256.tune.chunk = 256;
        opts_c256.tune.chunk_set = true;
        FlashNextEngine eng_c256(manifest_mtp_c256, kCtx, 1, opts_c256);
        auto * mk256 = eng_c256.mongrel_kv_injector();
        check(mk256 != nullptr, tag + "chunk=256 engine must expose MongrelKvInjector");
        if (mk256) {
            for (const auto & pg : {page_p128, page_p512}) {
                const std::string ptag = tag + "chunk=256 P0=" + std::to_string(pg.n_tokens) + " ";
                uint64_t st_p[5] = {}, st_m[5] = {};
                check(mk256->inject_mongrel_kv(0, pg).empty(), ptag + "plain MHSP inject failed");
                const auto out_p = run_decode(eng_c256, suffix_t320, 8u, 0, 0.0f, 1u, st_p);
                mk256->clear_mongrel_kv(0);

                check(mk256->inject_mongrel_kv(0, pg).empty(), ptag + "MTP MHSP inject failed");
                const auto out_m = run_decode(eng_c256, suffix_t320, 8u, 3, 0.0f, 1u, st_m);
                const auto diag_m = eng_c256.last_plan_diag();
                mk256->clear_mongrel_kv(0);
                check(diag_m.planned && diag_m.chunk == 256 && st_p[1] == 0u && st_m[1] > 0u,
                      ptag + "host_res && kv_inline MHSP MTP must run planned chunk=256 and draft");
                check(out_m == out_p, ptag + "host_res && kv_inline MHSP MTP must match plain bit-for-bit");
            }

            // Release GPU token_embd on an empty GPU cache so keep_embeddings == true exercises relative prompt_emb
            // across 2 chunks (P0=512 > T=320: [512, 768) and [768, 832) plus boundary token 768).
            mk256->set_mongrel_kv_gpu_cache_limits({0u, 0u, 0u});
            eng_c256.make_prefill_room(1u);
            uint64_t st_p_he[5] = {}, st_m_he[5] = {};
            check(mk256->inject_mongrel_kv(0, page_p512).empty(), tag + "chunk=256 host-emb plain inject failed");
            const auto out_p_he = run_decode(eng_c256, suffix_t320, 8u, 0, 0.0f, 1u, st_p_he);
            mk256->clear_mongrel_kv(0);

            check(mk256->inject_mongrel_kv(0, page_p512).empty(), tag + "chunk=256 host-emb MTP inject failed");
            const auto out_m_he = run_decode(eng_c256, suffix_t320, 8u, 3, 0.0f, 1u, st_m_he);
            const auto diag_he = eng_c256.last_plan_diag();
            mk256->clear_mongrel_kv(0);
            check(diag_he.planned && diag_he.chunk == 256 && st_m_he[1] > 0u,
                  tag + "chunk=256 host-emb MHSP MTP must draft");
            check(diag_he.prompt_emb_floats == suffix_t320.size() * size_t(kH),
                  tag + "chunk=256 prompt_emb must size to T*hidden (" +
                      std::to_string(suffix_t320.size() * size_t(kH)) + "), got " +
                      std::to_string(diag_he.prompt_emb_floats));
            check(out_m_he == out_p_he,
                  tag + "chunk=256 host-emb relative prompt_emb MHSP MTP must match plain bit-for-bit");
        }
    }

    // 7. Long-prefix / short-suffix bounded MTP capacity, QSA indexer cap, planner ctx_b, O(T*hidden)
    //    prompt_emb, grow_kept preservation, and MHSP <-> non-MHSP CUDA graph epoch transitions.
    {
        constexpr uint32_t kLongCtx = 16384u;
        constexpr uint32_t kLongPos = 8192u;
        const auto page_long = make_verified_mhsp(kLongCtx, kLongPos, 730u, "fn-mtp-long", 1u);
        FlashNextEngine eng_long(manifest_mtp, kLongCtx, 1, opts);
        auto * mkl = eng_long.mongrel_kv_injector();
        check(mkl != nullptr, tag + "long-prefix engine must expose MongrelKvInjector");
        if (mkl) {
            // 7a. Plain vs MTP on long prefix (n_pos=8192 -> trunk_kv_cap=13312) + short suffix (T=320, count=12):
            //     verify bounded mtp_kv_cap, actual KvBuf alloc rows, QsaIndexer max_cells, and planner ctx_b delta.
            uint64_t st_lp[5] = {}, st_lm[5] = {};
            check(mkl->inject_mongrel_kv(0, page_long).empty(), tag + "long plain MHSP inject failed");
            const auto out_lp = run_decode(eng_long, suffix_t320, 12u, 0, 0.0f, 1u, st_lp);
            const auto diag_lp = eng_long.last_plan_diag();
            mkl->clear_mongrel_kv(0);

            check(mkl->inject_mongrel_kv(0, page_long).empty(), tag + "long MTP MHSP inject failed");
            const auto out_lm = run_decode(eng_long, suffix_t320, 12u, 3, 0.0f, 1u, st_lm);
            const auto diag_lm = eng_long.last_plan_diag();
            mkl->clear_mongrel_kv(0);

            check(st_lp[1] == 0u && st_lm[1] > 0u, tag + "long-prefix MHSP MTP must draft tokens");
            check(out_lm == out_lp, tag + "long-prefix MHSP MTP must match plain bit-for-bit");
            check(diag_lm.trunk_kv_cap >= int(kLongPos) + 4096 && diag_lm.mtp_kv_cap == 1024 &&
                      diag_lm.mtp_kv_cap * 8 < diag_lm.trunk_kv_cap,
                  tag + "long-prefix MTP cap must stay bounded to suffix+reply (mtp=" +
                      std::to_string(diag_lm.mtp_kv_cap) + ", trunk=" + std::to_string(diag_lm.trunk_kv_cap) + ")");
            check(diag_lm.mtp_kv_alloc_rows == diag_lm.mtp_kv_cap && diag_lm.mtp_qsa_cap == diag_lm.mtp_kv_cap,
                  tag + "allocated MTP KvBuf rows (" + std::to_string(diag_lm.mtp_kv_alloc_rows) +
                      ") and QsaIndexer max_cells (" + std::to_string(diag_lm.mtp_qsa_cap) +
                      ") must match bounded mtp_kv_cap (" + std::to_string(diag_lm.mtp_kv_cap) + ")");

            const size_t bf16_row = size_t(2) * size_t(kAKVH) * size_t(kAD) * sizeof(uint16_t);
            const size_t bounded_mtp_ctx = tqllm::prefill_context_bytes(
                diag_lm.mtp_kv_cap, diag_lm.block, 1, kAKVH, kAD, kID, 4, 2048, bf16_row, false, 0);
            const size_t full_mtp_ctx = tqllm::prefill_context_bytes(
                diag_lm.trunk_kv_cap, diag_lm.block, 1, kAKVH, kAD, kID, 4, 2048, bf16_row, false, 0);
            const size_t delta_ctx = diag_lm.sized_context_bytes > diag_lp.sized_context_bytes
                ? diag_lm.sized_context_bytes - diag_lp.sized_context_bytes : 0u;
            check(diag_lp.planned && diag_lm.planned && delta_ctx > 0u &&
                      delta_ctx <= bounded_mtp_ctx && delta_ctx * 4u < full_mtp_ctx,
                  tag + "planner sized_context_bytes delta (" + std::to_string(delta_ctx) +
                      ") must reflect bounded MTP (" + std::to_string(bounded_mtp_ctx) +
                      ") rather than full-context MTP (" + std::to_string(full_mtp_ctx) + ")");

            // 7b. MHSP (mtp_cap=1024) -> non-MHSP (mtp_cap=trunk_kv_cap) -> MHSP (mtp_cap=2048) -> MHSP (mtp_cap=1024):
            //     verifies MTP CUDA graph epoch separation across changing MTP capacities and transitions.
            uint64_t st_np[5] = {}, st_nm[5] = {};
            const auto out_np = run_decode(eng_long, suffix_t320, 12u, 0, 0.0f, 1u, st_np);
            const auto out_nm = run_decode(eng_long, suffix_t320, 12u, 3, 0.0f, 1u, st_nm);
            const auto diag_nm = eng_long.last_plan_diag();
            check(st_nm[1] > 0u && out_nm == out_np,
                  tag + "MHSP -> non-MHSP transition must draft and match non-MHSP plain bit-for-bit");
            check(diag_nm.mtp_kv_cap == diag_nm.trunk_kv_cap && diag_nm.mtp_qsa_cap == diag_nm.trunk_kv_cap,
                  tag + "non-MHSP request after MHSP must restore full trunk_kv_cap for MTP");

            uint64_t st_b2[5] = {};
            check(mkl->inject_mongrel_kv(0, page_long).empty(), tag + "MHSP mtp_cap=2048 inject failed");
            const auto out_b2 = run_decode_prefix(eng_long, suffix_t320, 1200u, 12u, 3, 0.0f, 1u, st_b2);
            const auto diag_b2 = eng_long.last_plan_diag();
            mkl->clear_mongrel_kv(0);
            check(st_b2[1] > 0u && diag_b2.mtp_kv_cap == 2048 &&
                      diag_b2.mtp_kv_alloc_rows == 2048 && diag_b2.mtp_qsa_cap == 2048 &&
                      out_b2.size() >= out_lp.size() && std::equal(out_lp.begin(), out_lp.end(), out_b2.begin()),
                  tag + "non-MHSP -> MHSP (mtp_cap=2048) transition must preserve bound and exact tokens");

            uint64_t st_back[5] = {};
            check(mkl->inject_mongrel_kv(0, page_long).empty(), tag + "MHSP return mtp_cap=1024 inject failed");
            const auto out_back = run_decode(eng_long, suffix_t320, 12u, 3, 0.0f, 1u, st_back);
            const auto diag_back = eng_long.last_plan_diag();
            mkl->clear_mongrel_kv(0);
            check(st_back[1] > 0u && diag_back.mtp_kv_cap == 1024 && out_back == out_lp,
                  tag + "MHSP (2048) -> MHSP (1024) return transition must match baseline bit-for-bit");

            // 7c. grow_kept under MHSP: count=5000 exceeds initial trunk_kv_cap=13312 under default
            //     reserve (grows trunk to 16384 while bounding MTP to 6144); under TQFN_KV_GROW_REPLY=1
            //     reply_reserve caps at 2048 so trunk stays 13312 and MTP stays bounded to 3072.
            uint64_t st_gp[5] = {}, st_gm[5] = {};
            check(mkl->inject_mongrel_kv(0, page_long).empty(), tag + "grow_kept plain MHSP inject failed");
            const auto out_gp = run_decode_prefix(eng_long, suffix_t320, 5000u, 10u, 0, 0.0f, 1u, st_gp);
            mkl->clear_mongrel_kv(0);

            check(mkl->inject_mongrel_kv(0, page_long).empty(), tag + "grow_kept MTP MHSP inject failed");
            const auto out_gm = run_decode_prefix(eng_long, suffix_t320, 5000u, 10u, 3, 0.0f, 1u, st_gm);
            const auto diag_gm = eng_long.last_plan_diag();
            mkl->clear_mongrel_kv(0);
            const size_t grow_res = tqllm::flashnext::reply_reserve_rows(5000u, tqllm::flashnext::kv_grow_reply_on());
            const int exp_trunk = tqllm::flashnext::kv_grow_reply_on() ? diag_lm.trunk_kv_cap : int(kLongCtx);
            const int exp_mtp = tqllm::mhsp_mtp_capacity_rows(true, suffix_t320.size(), grow_res, 3, exp_trunk);
            check(st_gm[1] > 0u && diag_gm.trunk_kv_cap == exp_trunk &&
                      diag_gm.mtp_kv_cap == exp_mtp && diag_gm.mtp_kv_alloc_rows == exp_mtp &&
                      diag_gm.mtp_qsa_cap == exp_mtp && diag_gm.mtp_kv_cap < diag_gm.trunk_kv_cap,
                  tag + "grow_kept under MHSP must set trunk=" + std::to_string(exp_trunk) +
                      " and bound MTP=" + std::to_string(exp_mtp) + " (got trunk=" +
                      std::to_string(diag_gm.trunk_kv_cap) + ", mtp=" + std::to_string(diag_gm.mtp_kv_cap) + ")");
            const size_t cmp_n = std::min(out_gp.size(), out_gm.size());
            check(cmp_n >= 1u && cmp_n >= std::min<size_t>(10u, out_gp.size()) &&
                      std::equal(out_gp.begin(), out_gp.begin() + long(cmp_n), out_gm.begin()),
                  tag + "grow_kept under MHSP MTP must match plain bit-for-bit");

            // 7d. O(T * hidden) prompt_emb allocation on long prefix (P0=8192, T=320) when gpu_embd() == nullptr.
            mkl->set_mongrel_kv_gpu_cache_limits({0u, 0u, 0u});
            eng_long.make_prefill_room(1u);
            uint64_t st_lhe[5] = {};
            check(mkl->inject_mongrel_kv(0, page_long).empty(), tag + "long host-emb MHSP inject failed");
            const auto out_lhe = run_decode(eng_long, suffix_t320, 12u, 3, 0.0f, 1u, st_lhe);
            const auto diag_lhe = eng_long.last_plan_diag();
            mkl->clear_mongrel_kv(0);
            check(st_lhe[1] > 0u && out_lhe == out_lp,
                  tag + "long-prefix host-emb relative prompt_emb must match plain bit-for-bit");
            check(diag_lhe.prompt_emb_floats == suffix_t320.size() * size_t(kH),
                  tag + "long-prefix prompt_emb must allocate T*hidden (" +
                      std::to_string(suffix_t320.size() * size_t(kH)) + "), NOT (P0+T)*hidden, got " +
                      std::to_string(diag_lhe.prompt_emb_floats));
        }
    }

    // 8. Multi-slot (nslots == 2) must fail closed on MHSP requests (native_mtp()==false, offered==0).
    if (!exact_mode) {
        FnConfig opts_np2 = opts;
        opts_np2.parallel = true;
        FlashNextEngine eng_np2(manifest_mtp, kCtx, 2, opts_np2);
        auto * mk2 = eng_np2.mongrel_kv_injector();
        check(mk2 != nullptr, tag + "np=2 engine must expose MongrelKvInjector");
        if (mk2) {
            check(mk2->inject_mongrel_kv(0, page0).empty(), tag + "np=2 MHSP inject failed");
            eng_np2.select_slot(0);
            check(!eng_np2.native_mtp(), tag + "np=2 active MHSP must fail closed with native_mtp()==false");
            uint64_t st_np2[5] = {};
            const auto out_np2 = run_decode(eng_np2, suffix_t4, 10u, 3, 0.0f, 1u, st_np2);
            mk2->clear_mongrel_kv(0);
            check(st_np2[1] == 0u,
                  tag + "np=2 active MHSP must fail closed to plain decode (offered=" + std::to_string(st_np2[1]) + ")");
            check(out_np2 == out_t4_plain,
                  tag + "np=2 active MHSP plain fallback must match single-slot plain output bit-for-bit");
        }
    }

    check(stream_healthy(), tag + "CUDA device healthy");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::puts("qwen4exp-mongrelkv-cache: skipped (no CUDA device)");
        return 77;
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp = fs::temp_directory_path() / ("tqllm_qwen4_mk_cache_" + std::to_string(stamp));
    fs::create_directories(tmp);
    struct Cleaner {
        fs::path p;
        ~Cleaner() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleaner{tmp};

    try {
        const std::string gguf_path = (tmp / "tiny_qwen4_mk.gguf").string();
        write_tiny_qwen4exp_gguf(gguf_path);

        char prog[] = "test-qwen4exp-mongrelkv-cache";
        char unused[] = "-";
        std::string gguf_arg = gguf_path;
        char * argv[] = {prog, unused, gguf_arg.data()};
        Checkpoint cp(3, argv);
        const std::string pack_path = (tmp / "tiny_qwen4_mk.tqfnexp").string();
        tqllm::write_packed_experts(pack_path, cp.config.layers, cp.config.experts, false, [&](int l, int e) {
            return repack_expert(cp, l, e, false);
        });
        const std::string manifest_path = (tmp / "tiny_qwen4_mk.tqfn").string();
        write_manifest(manifest_path, gguf_path, pack_path, /*drafts=*/0, /*chunk=*/16384);
        const std::string manifest_mtp_path = (tmp / "tiny_qwen4_mk_mtp.tqfn").string();
        write_manifest(manifest_mtp_path, gguf_path, pack_path, /*drafts=*/3, /*chunk=*/16384);
        const std::string manifest_mtp_c64_path = (tmp / "tiny_qwen4_mk_mtp_c64.tqfn").string();
        write_manifest(manifest_mtp_c64_path, gguf_path, pack_path, /*drafts=*/3, /*chunk=*/64);
        const std::string manifest_mtp_c256_path = (tmp / "tiny_qwen4_mk_mtp_c256.tqfn").string();
        write_manifest(manifest_mtp_c256_path, gguf_path, pack_path, /*drafts=*/3, /*chunk=*/256);

        run_mode_suite(manifest_path, /*exact_mode=*/false);
        run_mode_suite(manifest_path, /*exact_mode=*/true);
        run_mtp_suite(manifest_mtp_path, manifest_mtp_c64_path, manifest_mtp_c256_path, /*exact_mode=*/false);
        run_mtp_suite(manifest_mtp_path, manifest_mtp_c64_path, manifest_mtp_c256_path, /*exact_mode=*/true);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "  FAIL: exception: %s\n", e.what());
        ++g_failures;
    }
    if (g_failures) return 1;
    std::puts("qwen4exp-mongrelkv-cache: ok");
    return 0;
}
