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
    const uint16_t small_d = 0x2000;
    const uint16_t small_m = 0x1c00;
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

void write_manifest(const std::string & path, const std::string & gguf, const std::string & pack) {
    std::ofstream out(path);
    out << "gguf=" << gguf << "\n"
        << "experts=" << pack << "\n"
        << "slots=4\n"
        << "drafts=0\n"
        << "chunk=512\n";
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

std::vector<uint32_t> run_greedy(FlashNextEngine & eng, const std::vector<uint32_t> & prompt, uint32_t count) {
    eng.select_slot(0);
    eng.set_sampling(0.0f, 1.0f, 0, 1);
    eng.spec_begin(prompt, count, 0);
    while (eng.spec_advance()) {}
    return eng.spec_finish(nullptr);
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

    // 2. Cold MHSP inject -> warm GPU cache hit (exact stats + bit-exact decode parity).
    const auto page0 = make_verified_mhsp(kCtx, 16u, 500u, "fn-t0", 0u);
    const std::vector<uint32_t> suffix = {120u, 240u, 360u, 480u};
    const auto st0 = mk->mongrel_kv_gpu_cache_stats();
    check(st0.hits == 0u && st0.misses == 0u && st0.entries == 0u && st0.bytes == 0u,
          tag + "expected empty initial GPU cache");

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

    // 4. Tight-VRAM planner eviction reclaim: populate cache, tighten VramBudget so free_now() < plan_need + headroom,
    //    and prove the planner evicts mk_gpu_cache_ cleanly without PlanShort/OOM while preserving (from_budget, room, chunk, block).
    {
        std::vector<MongrelKvVerifiedPage> fill_pages;
        for (uint32_t i = 0; i < 4u; ++i) {
            fill_pages.push_back(make_verified_mhsp(kCtx, 16u, 700u + i * 19u, "fn-fill-" + std::to_string(i), 0u));
            check(mk->inject_mongrel_kv(0, fill_pages.back()).empty(), tag + "fill cache inject failed");
            mk->clear_mongrel_kv(0);
        }
        const auto st_pre_tight = mk->mongrel_kv_gpu_cache_stats();
        check(st_pre_tight.entries >= 4u && st_pre_tight.bytes >= 4u * entry_bytes,
              tag + "expected >=4 cached MHSP entries before tight-VRAM planner test");

        // Cap process VRAM so device_free_bytes() sits ~576 MiB above current usage: enough for the
        // ~260-300 MiB synthetic prefill to succeed, yet below both plan_budget and (plan.need +
        // kNoBorrowHeadroom), triggering planner-side GPU cache eviction in both default and --exact modes.
        const size_t used_now = tqllm::process_vram_bytes();
        const size_t tight_ceiling = used_now + (size_t(576) << 20);
        tqllm::VramBudget tight_budget(tight_ceiling);
        const auto out_tight = run_greedy(eng, long_prompt, 4u);
        const auto diag_tight = eng.last_plan_diag();
        const auto st_post_tight = mk->mongrel_kv_gpu_cache_stats();
        check(st_post_tight.evictions > st_pre_tight.evictions &&
              st_post_tight.entries == 0u && st_post_tight.bytes == 0u,
              tag + "tight-VRAM planner must evict Flash-Next GPU cache entries to reclaim room");
        check(diag_tight.planned && diag_tight.chunk == diag_clean.chunk && diag_tight.block == diag_clean.block,
              tag + "tight-VRAM planner with cache reclaim must preserve chunk/block");
        if (exact_mode) {
            check(diag_tight.from_budget == diag_clean.from_budget && diag_tight.room == diag_clean.room,
                  tag + "exact single-slot mode must preserve from_budget/room while reclaiming cache");
        }
        check(out_tight == out_clean, tag + "tight-VRAM planner output mismatch");
    }

    if (exact_mode) return;  // Remaining cache/fault/eviction checks are mode-independent; run once in default mode.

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

        auto page_g1 = page0;
        page_g1.cache_generation = 1u;
        const auto st_g0 = mk->mongrel_kv_gpu_cache_stats();
        check(mk->inject_mongrel_kv(0, page_g1).empty(), tag + "gen1 inject failed");
        mk->clear_mongrel_kv(0);
        const auto st_g1 = mk->mongrel_kv_gpu_cache_stats();
        check(st_g1.evictions >= st_g0.evictions + 1u && st_g1.misses == st_g0.misses + 1u && st_g1.entries == 1u,
              tag + "generation bump must evict stale Flash-Next GPU cache entries");

        // Entry cap (max_entries=2) + byte cap oversized refusal + headroom guard
        mk->set_mongrel_kv_gpu_cache_limits({2u, kMongrelKvGpuCacheMaxBytes, 0u});
        std::vector<MongrelKvVerifiedPage> extra;
        for (uint32_t i = 0; i < 3u; ++i) {
            extra.push_back(make_verified_mhsp(kCtx, 16u, 900u + i * 23u, "fn-ev-" + std::to_string(i), 1u));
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
        write_manifest(manifest_path, gguf_path, pack_path);

        run_mode_suite(manifest_path, /*exact_mode=*/false);
        run_mode_suite(manifest_path, /*exact_mode=*/true);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "  FAIL: exception: %s\n", e.what());
        ++g_failures;
    }
    if (g_failures) return 1;
    std::puts("qwen4exp-mongrelkv-cache: ok");
    return 0;
}
