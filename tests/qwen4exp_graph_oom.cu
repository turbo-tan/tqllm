// Red-first TDD test for GitHub Issue #170: decode graph capture OOM failover.
// Verifies that when graph capture or instantiation hits cudaErrorMemoryAllocation
// (FullStepGraphs, DecodeGraphs, or MtpGraphs):
//   1. cudaGetLastError() is cleared (cudaSuccess),
//   2. partial cudaGraph_t / slot / spare handles are cleanly destroyed without leak,
//   3. graph capture is disabled and step / verify / mtp complete via eager fallback
//      without throwing "decode graphs: out of memory", and
//   4. output logits and draft tokens match captured-graph execution bit-for-bit.
#include "fn_graphs.hpp"
#include "fn_model.hpp"
#include "experts/moe_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

static int g_failures = 0;

static void check(bool ok, const std::string & what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        std::fflush(stdout);
        ++g_failures;
    }
}

__global__ void add_kernel(const float * in, float * out, int n, float bias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] + bias;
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

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static std::vector<char> make_f32_bytes(size_t count, float val) {
    std::vector<char> out(count * 4);
    for (size_t i = 0; i < count; ++i) std::memcpy(out.data() + i * 4, &val, 4);
    return out;
}

static std::vector<char> make_f32_pattern(size_t count, std::mt19937 & rng, float scale) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<char> out(count * 4);
    for (size_t i = 0; i < count; ++i) {
        const float v = nd(rng);
        std::memcpy(out.data() + i * 4, &v, 4);
    }
    return out;
}

static std::vector<char> make_bf16_pattern(size_t count, std::mt19937 & rng, float scale) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<char> out(count * 2);
    for (size_t i = 0; i < count; ++i) {
        const uint16_t b = f32_to_bf16(nd(rng));
        std::memcpy(out.data() + i * 2, &b, 2);
    }
    return out;
}

static std::vector<char> make_quant_bytes(uint32_t type, size_t elems, std::mt19937 & rng) {
    uint64_t blk = 0, bpb = 0;
    if (!tqllm::gguf_block_layout(type, blk, bpb)) throw std::runtime_error("unsupported quant type in fixture");
    const size_t nblk = elems / size_t(blk);
    std::vector<char> raw(nblk * size_t(bpb));
    std::uniform_int_distribution<int> dist(0, 255);
    for (auto & c : raw) c = char(dist(rng));
    // Use small finite FP16 super-block scales (0x2000 = 2^-7) so activations stay well within FP16 range.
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

static void write_tiny_qwen4exp_gguf(const std::string & path, bool qsa_tc_shape = false,
                                     uint32_t embd_type = tqllm::GGML_Q5_K, uint32_t ple_type = tqllm::GGML_BF16) {
    constexpr uint32_t H = 256, HC = 2, HCLR = 16, EXP = 4, TOPK = 2, EFF = 256, SFF = 256;
    const uint32_t AH = qsa_tc_shape ? 8 : 4, AKVH = 1, AD = qsa_tc_shape ? 256 : 128, ROPY = 64;
    constexpr uint32_t KH = 1, VH = 2, SD = 128, CK = 4;
    constexpr uint32_t IH = 4, ID = 128, ITOP = 2048, VOC = 64;
    constexpr uint32_t TRUNK = 2, BLOCKS = 3;

    std::mt19937 rng(2026);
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

    auto make_table = [&](uint32_t ty, size_t elems) {
        return ty == tqllm::GGML_BF16 ? make_bf16_pattern(elems, rng, 0.05f) : make_quant_bytes(ty, elems, rng);
    };
    add2("token_embd.weight", embd_type, H, VOC, make_table(embd_type, size_t(H) * VOC));
    add2("per_layer_token_embd.weight", ple_type, H, 16, make_table(ple_type, size_t(H) * 16));
    add1("output_hc_norm.weight", tqllm::GGML_F32, H * HC, make_f32_bytes(H * HC, 1.f));
    add2("output_hc_down.weight", tqllm::GGML_BF16, H * HC, HCLR, make_bf16_pattern(size_t(H) * HC * HCLR, rng, 0.02f));
    add2("output_hc_up.weight", tqllm::GGML_BF16, HCLR, H * HC, make_bf16_pattern(size_t(HCLR) * H * HC, rng, 0.02f));
    add1("output_norm.weight", tqllm::GGML_F32, H, make_f32_bytes(H, 1.f));
    add2("output.weight", tqllm::GGML_Q4_K, H, VOC, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * VOC, rng));

    for (uint32_t l = 0; l < BLOCKS; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add1(p + "hc_attn_norm.weight", tqllm::GGML_F32, H * HC, make_f32_bytes(H * HC, 1.f));
        add2(p + "hc_attn_down.weight", tqllm::GGML_BF16, H * HC, HCLR, make_bf16_pattern(size_t(H) * HC * HCLR, rng, 0.02f));
        add2(p + "hc_attn_up.weight", tqllm::GGML_BF16, HCLR, H * HC, make_bf16_pattern(size_t(HCLR) * H * HC, rng, 0.02f));
        add2(p + "hc_attn_inject.weight", tqllm::GGML_BF16, H * HC, HC, make_bf16_pattern(size_t(H) * HC * HC, rng, 0.02f));
        add1(p + "hc_ffn_norm.weight", tqllm::GGML_F32, H * HC, make_f32_bytes(H * HC, 1.f));
        add2(p + "hc_ffn_down.weight", tqllm::GGML_BF16, H * HC, HCLR, make_bf16_pattern(size_t(H) * HC * HCLR, rng, 0.02f));
        add2(p + "hc_ffn_up.weight", tqllm::GGML_BF16, HCLR, H * HC, make_bf16_pattern(size_t(HCLR) * H * HC, rng, 0.02f));
        add2(p + "hc_ffn_inject.weight", tqllm::GGML_BF16, H * HC, HC, make_bf16_pattern(size_t(H) * HC * HC, rng, 0.02f));

        add1(p + "attn_norm.weight", tqllm::GGML_F32, H, make_f32_bytes(H, 1.f));
        if (l == 0) {
            add2(p + "ple_key.weight", tqllm::GGML_Q4_K, H, H * HC, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * H * HC, rng));
            add2(p + "ple_value.weight", tqllm::GGML_Q4_K, H, H, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * H, rng));
            add1(p + "ple_norm_key.weight", tqllm::GGML_F32, H * HC, make_f32_bytes(H * HC, 1.f));
            add1(p + "ple_norm_query.weight", tqllm::GGML_F32, H * HC, make_f32_bytes(H * HC, 1.f));
            add1(p + "ple_norm_conv.weight", tqllm::GGML_F32, H * HC, make_f32_bytes(H * HC, 1.f));
            add2(p + "ple_conv1d.weight", tqllm::GGML_F32, CK, H * HC, make_f32_pattern(size_t(CK) * H * HC, rng, 0.05f));
            const uint32_t ch = (2 * KH + VH) * SD;
            add2(p + "attn_qkv.weight", tqllm::GGML_Q4_K, H, ch, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * ch, rng));
            add2(p + "attn_gate.weight", tqllm::GGML_Q4_K, H, VH * SD, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * VH * SD, rng));
            add2(p + "ssm_alpha.weight", tqllm::GGML_BF16, H, VH, make_bf16_pattern(size_t(H) * VH, rng, 0.02f));
            add2(p + "ssm_beta.weight", tqllm::GGML_BF16, H, VH, make_bf16_pattern(size_t(H) * VH, rng, 0.02f));
            add1(p + "ssm_a", tqllm::GGML_F32, VH, make_f32_bytes(VH, -0.5f));
            add1(p + "ssm_dt.bias", tqllm::GGML_F32, VH, make_f32_bytes(VH, 0.1f));
            add2(p + "ssm_conv1d.weight", tqllm::GGML_F32, CK, ch, make_f32_pattern(size_t(CK) * ch, rng, 0.05f));
            add1(p + "ssm_norm.weight", tqllm::GGML_F32, SD, make_f32_bytes(SD, 1.f));
            add2(p + "ssm_out.weight", tqllm::GGML_Q4_K, VH * SD, H, make_quant_bytes(tqllm::GGML_Q4_K, size_t(VH) * SD * H, rng));
        } else {
            add2(p + "attn_q.weight", tqllm::GGML_Q4_K, H, AH * AD * 2, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * AH * AD * 2, rng));
            add2(p + "attn_k.weight", tqllm::GGML_Q4_K, H, AKVH * AD, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * AKVH * AD, rng));
            add2(p + "attn_v.weight", tqllm::GGML_Q4_K, H, AKVH * AD, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * AKVH * AD, rng));
            add1(p + "attn_q_norm.weight", tqllm::GGML_F32, AD, make_f32_bytes(AD, 1.f));
            add1(p + "attn_k_norm.weight", tqllm::GGML_F32, AD, make_f32_bytes(AD, 1.f));
            add2(p + "attn_output.weight", tqllm::GGML_Q4_K, AH * AD, H, make_quant_bytes(tqllm::GGML_Q4_K, size_t(AH) * AD * H, rng));
            add2(p + "indexer.k_proj.weight", tqllm::GGML_BF16, H, ID, make_bf16_pattern(size_t(H) * ID, rng, 0.02f));
            add1(p + "indexer.k_norm.weight", tqllm::GGML_F32, ID, make_f32_bytes(ID, 1.f));
            add2(p + "indexer.q_proj.weight", tqllm::GGML_BF16, H, IH * ID, make_bf16_pattern(size_t(H) * IH * ID, rng, 0.02f));
            add1(p + "indexer.q_norm.weight", tqllm::GGML_F32, ID, make_f32_bytes(ID, 1.f));
            add2(p + "indexer.weights_proj.weight", tqllm::GGML_BF16, H, IH, make_bf16_pattern(size_t(H) * IH, rng, 0.02f));
        }

        add2(p + "ffn_gate_inp.weight", tqllm::GGML_F32, H, EXP, make_f32_pattern(size_t(H) * EXP, rng, 0.05f));
        add1(p + "ffn_gate_inp_shexp.weight", tqllm::GGML_F32, H, make_f32_pattern(H, rng, 0.05f));
        add2(p + "ffn_gate_shexp.weight", tqllm::GGML_Q4_K, H, SFF, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * SFF, rng));
        add2(p + "ffn_up_shexp.weight", tqllm::GGML_Q4_K, H, SFF, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * SFF, rng));
        add2(p + "ffn_down_shexp.weight", tqllm::GGML_Q4_K, SFF, H, make_quant_bytes(tqllm::GGML_Q4_K, size_t(SFF) * H, rng));
        add3(p + "ffn_gate_exps.weight", tqllm::GGML_Q4_K, H, EFF, EXP, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * EFF * EXP, rng));
        add3(p + "ffn_up_exps.weight", tqllm::GGML_Q4_K, H, EFF, EXP, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * EFF * EXP, rng));
        add3(p + "ffn_down_exps.weight", tqllm::GGML_Q4_K, EFF, H, EXP, make_quant_bytes(tqllm::GGML_Q4_K, size_t(EFF) * H * EXP, rng));

        if (l == TRUNK) {
            const std::string nx = p + "nextn.";
            add1(nx + "enorm.weight", tqllm::GGML_F32, H, make_f32_bytes(H, 1.f));
            add1(nx + "hnorm.weight", tqllm::GGML_F32, H * HC, make_f32_bytes(H * HC, 1.f));
            add2(nx + "eh_proj.weight", tqllm::GGML_Q4_K, 2 * H, H, make_quant_bytes(tqllm::GGML_Q4_K, size_t(2) * H * H, rng));
            add1(nx + "hc_head_norm.weight", tqllm::GGML_F32, H * HC, make_f32_bytes(H * HC, 1.f));
            add2(nx + "hc_head_down.weight", tqllm::GGML_BF16, H * HC, HCLR, make_bf16_pattern(size_t(H) * HC * HCLR, rng, 0.02f));
            add2(nx + "hc_head_up.weight", tqllm::GGML_BF16, HCLR, H * HC, make_bf16_pattern(size_t(HCLR) * H * HC, rng, 0.02f));
        }
    }

    const std::pair<const char *, uint32_t> u32_kv[] = {
        {"block_count", BLOCKS}, {"nextn_predict_layers", 1}, {"embedding_length", H},
        {"expert_count", EXP}, {"expert_used_count", TOPK}, {"expert_feed_forward_length", EFF},
        {"expert_shared_feed_forward_length", SFF}, {"hyper_connection.count", HC},
        {"hyper_connection.low_rank", HCLR}, {"ssm.group_count", KH},
        {"ssm.time_step_rank", VH}, {"ssm.state_size", SD}, {"ssm.conv_kernel", CK},
        {"ssm.inner_size", VH * SD}, {"attention.head_count", AH},
        {"attention.head_count_kv", AKVH}, {"attention.key_length", AD},
        {"rope.dimension_count", ROPY}, {"rope.freq_base", 10000},
        {"attention.indexer.head_count", IH}, {"attention.indexer.key_length", ID},
        {"attention.indexer.top_k", ITOP}, {"ple.conv_kernel", CK},
        {"embedding_length_per_layer_input", H}, {"ple.ngram_size", 2},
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
    put_pod<uint64_t>(hdr, BLOCKS);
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

static void test_decode_graphs_unit_oom() {
    using tqllm::flashnext::DecodeGraphs;
    using tqllm::flashnext::next_graph_owner;

    constexpr int N = 256;
    float * d_in = nullptr;
    float * d_out = nullptr;
    if (cudaMalloc(&d_in, N * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_out, N * sizeof(float)) != cudaSuccess) {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        throw std::runtime_error("cudaMalloc failed in unit setup");
    }
    std::vector<float> h_in(N);
    for (int i = 0; i < N; ++i) h_in[size_t(i)] = float(i) * 0.25f;
    cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    DecodeGraphs g;

    // Warm up owner A and release it so spare_execs() is populated.
    const uint64_t owner_a = next_graph_owner();
    for (int s = 0; s < 4; ++s) {
        const bool cap = g.capture(owner_a, 0, 1, false);
        if (cap) cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
        add_kernel<<<1, N, 0, cudaStreamPerThread>>>(d_in, d_out, N, 1.5f);
        if (cap) {
            cudaGraph_t cg = nullptr;
            cudaStreamEndCapture(cudaStreamPerThread, &cg);
            g.launch(owner_a, 0, 1, cg, cudaStreamPerThread);
        }
    }
    cudaStreamSynchronize(cudaStreamPerThread);
    g.release(owner_a);
    check(g.spare_execs() > 0, "DecodeGraphs unit: owner A populated spare_execs");

    // Owner B: run two plain steps, then inject OOM on step 3's instantiate.
    const uint64_t owner_b = next_graph_owner();
    bool oom_caught_by_fallback = false;
    for (int s = 0; s < 5; ++s) {
        cudaMemsetAsync(d_out, 0, N * sizeof(float), cudaStreamPerThread);
        const bool cap = g.capture(owner_b, 0, 2, false);
        if (s == 2) check(cap, "DecodeGraphs unit: step 2 enters capture");
        if (s >= 3) check(!cap, "DecodeGraphs unit: capture disabled after OOM");
        if (cap) {
            g.fail_instantiate_for_test = 1;
            cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
            add_kernel<<<1, N, 0, cudaStreamPerThread>>>(d_in, d_out, N, 1.5f);
            cudaGraph_t cg = nullptr;
            cudaStreamEndCapture(cudaStreamPerThread, &cg);
            bool launched = false;
            try {
                launched = g.try_launch(owner_b, 0, 2, cg, cudaStreamPerThread);
            } catch (const std::exception &) {
                launched = false;
            }
            if (!launched) {
                oom_caught_by_fallback = true;
                add_kernel<<<1, N, 0, cudaStreamPerThread>>>(d_in, d_out, N, 1.5f);
            }
        } else {
            add_kernel<<<1, N, 0, cudaStreamPerThread>>>(d_in, d_out, N, 1.5f);
        }
        cudaStreamSynchronize(cudaStreamPerThread);
        check(cudaGetLastError() == cudaSuccess, "DecodeGraphs unit: cudaGetLastError cleared after step");
        std::vector<float> h_out(N, 0.f);
        cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost);
        bool exact = true;
        for (int i = 0; i < N; ++i) {
            if (h_out[size_t(i)] != h_in[size_t(i)] + 1.5f) { exact = false; break; }
        }
        check(exact, "DecodeGraphs unit: output exact on step " + std::to_string(s));
    }
    check(oom_caught_by_fallback, "DecodeGraphs unit: fallback triggered on injected OOM");
    check(g.is_disabled(owner_b), "DecodeGraphs unit: owner B marked disabled after OOM");
    check(g.spare_execs() == 0, "DecodeGraphs unit: spare_execs reclaimed on OOM");
    check(g.execs() == 0, "DecodeGraphs unit: no partial/broken execs left in pool");
    g.release(owner_b);

    cudaFree(d_in);
    cudaFree(d_out);
}

static void cpu_topk_ref(const float * logits_row, const int * slot_of, int e, int k,
                         std::vector<int> & ids, std::vector<int> & slots,
                         std::vector<float> & weights, float & shared_w) {
    float mx = logits_row[0];
    for (int i = 1; i < e; ++i) mx = std::max(mx, logits_row[i]);
    std::vector<float> p(size_t(e), 0.f);
    float sum = 0.f;
    for (int i = 0; i < e; ++i) {
        p[size_t(i)] = std::exp(logits_row[i] - mx);
        sum += p[size_t(i)];
    }
    for (int i = 0; i < e; ++i) p[size_t(i)] /= sum;
    ids.assign(size_t(k), 0);
    slots.assign(size_t(k), 0);
    weights.assign(size_t(k), 0.f);
    float selected = 0.f;
    for (int j = 0; j < k; ++j) {
        int bi = 0;
        float bv = -1.f;
        for (int i = 0; i < e; ++i) {
            if (p[size_t(i)] > bv) {
                bv = p[size_t(i)];
                bi = i;
            }
        }
        ids[size_t(j)] = bi;
        slots[size_t(j)] = slot_of[bi];
        weights[size_t(j)] = bv;
        selected += bv;
        p[size_t(bi)] = -1.f;
    }
    const float denom = std::max(selected, 6.103515625e-5f);
    for (int j = 0; j < k; ++j) weights[size_t(j)] /= denom;
    shared_w = 1.f / (1.f + std::exp(-logits_row[e]));
}

static void test_moe_topk_slots_correctness() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    // 1. tqllm_cuda::moe_topk_slots(n=4, e=256, k=8): exercises topk_slots_256_k / topk_slots_256_body.
    {
        constexpr int N = 4, E = 256, K = 8;
        std::vector<float> h_logits(size_t(N) * (E + 1));
        for (float & v : h_logits) v = dist(rng);
        std::vector<int> h_slot_of(E);
        for (int i = 0; i < E; ++i) h_slot_of[size_t(i)] = (i * 17 + 5) % E;

        Device<float> d_logits(h_logits.size()), d_weights(size_t(N) * K), d_shared(N);
        Device<int> d_slot_of(h_slot_of.size()), d_ids(size_t(N) * K), d_slots(size_t(N) * K);
        d_logits.put(h_logits);
        d_slot_of.put(h_slot_of);
        tqllm_cuda::moe_topk_slots(d_logits.p, d_slot_of.p, d_ids.p, d_slots.p, d_weights.p, d_shared.p,
                                   E, K, N, 1.f, 0, true, nullptr);
        cudaDeviceSynchronize();
        check(cudaGetLastError() == cudaSuccess, "moe_topk_slots(n=4,e=256,k=8): no CUDA error");

        const auto got_ids = d_ids.get(), got_slots = d_slots.get();
        const auto got_w = d_weights.get(), got_sw = d_shared.get();
        for (int t = 0; t < N; ++t) {
            std::vector<int> r_ids, r_slots;
            std::vector<float> r_w;
            float r_sw = 0.f;
            cpu_topk_ref(h_logits.data() + size_t(t) * (E + 1), h_slot_of.data(), E, K, r_ids, r_slots, r_w, r_sw);
            bool ids_ok = true, slots_ok = true;
            float max_w_err = std::fabs(got_sw[size_t(t)] - r_sw);
            for (int j = 0; j < K; ++j) {
                const size_t idx = size_t(t) * K + size_t(j);
                if (got_ids[idx] != r_ids[size_t(j)]) ids_ok = false;
                if (got_slots[idx] != r_slots[size_t(j)]) slots_ok = false;
                max_w_err = std::max(max_w_err, std::fabs(got_w[idx] - r_w[size_t(j)]));
            }
            check(ids_ok && slots_ok && max_w_err < 1e-4f,
                  "moe_topk_slots(n=4,e=256,k=8) token " + std::to_string(t) + " matches CPU ref");
        }
        Device<float> ref_w(size_t(N) * K), ref_sw(N);
        Device<int> ref_ids(size_t(N) * K);
        tqllm_cuda::moe_topk(d_logits.p, ref_ids.p, ref_w.p, ref_sw.p, E, K, N, 1.f, nullptr);
        cudaDeviceSynchronize();
        const auto r_ids_v = ref_ids.get();
        const auto r_w_v = ref_w.get(), r_sw_v = ref_sw.get();
        check(got_ids == r_ids_v &&
              std::memcmp(got_w.data(), r_w_v.data(), got_w.size() * sizeof(float)) == 0 &&
              std::memcmp(got_sw.data(), r_sw_v.data(), got_sw.size() * sizeof(float)) == 0,
              "moe_topk_slots(n=4,e=256,k=8) matches moe_topk bit-for-bit");
    }

    // 2. tqllm_cuda::moe_route_topk_slots_f32: (e=4, k=2..4), (e=128, k=2..8), and (e=256, k=2..8).
    struct Case { int e; int k; int h; };
    const Case cases[] = {{4, 2, 256}, {4, 4, 256}, {128, 2, 256}, {128, 8, 256}, {128, 8, 2048}, {256, 2, 256}, {256, 8, 256}, {256, 8, 2048}};
    for (const auto & cs : cases) {
        std::vector<float> h_wg(size_t(cs.e) * cs.h), h_ws(cs.h), h_x(cs.h);
        for (float & v : h_wg) v = dist(rng) * 0.1f;
        for (float & v : h_ws) v = dist(rng) * 0.1f;
        for (float & v : h_x) v = dist(rng) * 0.25f;
        std::vector<int> h_slot_of(size_t(cs.e));
        for (int i = 0; i < cs.e; ++i) h_slot_of[size_t(i)] = (i * 13 + 3) % cs.e;

        std::vector<float> ref_logits(size_t(cs.e) + 1, 0.f);
        for (int r = 0; r < cs.e; ++r) {
            double s = 0.0;
            for (int c = 0; c < cs.h; ++c) s += double(h_wg[size_t(r) * cs.h + c]) * double(h_x[size_t(c)]);
            ref_logits[size_t(r)] = float(s);
        }
        {
            double s = 0.0;
            for (int c = 0; c < cs.h; ++c) s += double(h_ws[size_t(c)]) * double(h_x[size_t(c)]);
            ref_logits[size_t(cs.e)] = float(s);
        }
        std::vector<int> r_ids, r_slots;
        std::vector<float> r_w;
        float r_sw = 0.f;
        cpu_topk_ref(ref_logits.data(), h_slot_of.data(), cs.e, cs.k, r_ids, r_slots, r_w, r_sw);

        Device<float> d_wg(h_wg.size()), d_ws(h_ws.size()), d_x(h_x.size()), d_logits(size_t(cs.e) + 1), d_w(size_t(cs.k)), d_sw(1);
        Device<int> d_slot_of(h_slot_of.size()), d_ids(size_t(cs.k)), d_slots(size_t(cs.k));
        d_wg.put(h_wg);
        d_ws.put(h_ws);
        d_x.put(h_x);
        d_slot_of.put(h_slot_of);
        for (int rep = 0; rep < 3; ++rep) {
            tqllm_cuda::moe_route_topk_slots_f32(d_wg.p, d_ws.p, d_x.p, d_logits.p, d_slot_of.p,
                                                 d_ids.p, d_slots.p, d_w.p, d_sw.p,
                                                 cs.e, cs.h, cs.k, 1.f, 0, true, nullptr);
        }
        cudaDeviceSynchronize();
        check(cudaGetLastError() == cudaSuccess,
              "moe_route_topk_slots_f32(e=" + std::to_string(cs.e) + ",k=" + std::to_string(cs.k) + "): no CUDA error");

        const auto got_ids = d_ids.get(), got_slots = d_slots.get();
        const auto got_w = d_w.get(), got_sw = d_sw.get();
        bool ids_ok = (got_ids == r_ids);
        bool slots_ok = (got_slots == r_slots);
        float max_w_err = std::fabs(got_sw[0] - r_sw);
        for (int j = 0; j < cs.k; ++j) max_w_err = std::max(max_w_err, std::fabs(got_w[size_t(j)] - r_w[size_t(j)]));
        check(ids_ok && slots_ok && max_w_err < 1e-4f,
              "moe_route_topk_slots_f32(e=" + std::to_string(cs.e) + ",k=" + std::to_string(cs.k) + ") matches CPU ref");
        Device<float> ref_logits_d(size_t(cs.e) + 1), ref_w_d(size_t(cs.k)), ref_sw_d(1);
        Device<int> ref_ids_d(size_t(cs.k));
        tqllm_cuda::fn_gemv_f32_tokens_ld(d_wg.p, d_x.p, ref_logits_d.p, cs.e, cs.h, 1, cs.e + 1, nullptr, d_ws.p);
        tqllm_cuda::moe_topk(ref_logits_d.p, ref_ids_d.p, ref_w_d.p, ref_sw_d.p, cs.e, cs.k, 1, 1.f, nullptr);
        cudaDeviceSynchronize();
        const auto got_l = d_logits.get(), ref_l = ref_logits_d.get();
        const auto r_ids_d = ref_ids_d.get();
        const auto r_w_d = ref_w_d.get(), r_sw_d = ref_sw_d.get();
        check(std::memcmp(got_l.data(), ref_l.data(), got_l.size() * sizeof(float)) == 0 &&
              got_ids == r_ids_d &&
              std::memcmp(got_w.data(), r_w_d.data(), got_w.size() * sizeof(float)) == 0 &&
              std::memcmp(got_sw.data(), r_sw_d.data(), sizeof(float)) == 0,
              "moe_route_topk_slots_f32(e=" + std::to_string(cs.e) + ",k=" + std::to_string(cs.k) + ",h=" + std::to_string(cs.h) + ") matches fn_gemv_f32+moe_topk bit-for-bit");
    }
}

struct TinyModelFixture {
    struct ArenaOwner {
        ScratchArena arena;
        explicit ArenaOwner(size_t bytes = size_t(64) << 20) {
            arena.size = bytes;
            if (cudaMalloc(&arena.base, arena.size) != cudaSuccess) throw std::runtime_error("arena cudaMalloc failed");
            g_arena = &arena;
        }
        ~ArenaOwner() {
            g_arena = nullptr;
            if (arena.base) cudaFree(arena.base);
        }
    };

    ArenaOwner arena_owner;
    std::unique_ptr<Checkpoint> cp;
    Fixtures fx;
    std::unique_ptr<MixedExpertCache> trunk_cache;
    std::unique_ptr<MixedExpertCache> mtp_cache;

    TinyModelFixture(const std::string & gguf_path, int kv_cap, bool enable_gpu_embd = true, bool enable_gpu_ple = false) {
        char prog[] = "test-qwen4exp-graph-oom";
        char unused[] = "-";
        std::string path_copy = gguf_path;
        char * argv[] = {prog, unused, path_copy.data()};
        cp = std::make_unique<Checkpoint>(3, argv);
        cp->resident = true;
        cp->run.draft_tau = 0.5f;
        cp->rt.kv_capacity = kv_cap;
        cp->rt.kv_capacity_full = kv_cap;
        if (enable_gpu_embd) cp->prepare_gpu_embd();
        if (enable_gpu_ple) {
            (void) cp->file("per_layer_token_embd.weight").warm_tensor("per_layer_token_embd.weight", 2);
            cp->prepare_gpu_ple();
        }
        const auto & c = cp->config;
        trunk_cache = std::make_unique<MixedExpertCache>(
            c.layers, c.experts, c.hidden, c.expert_ff, c.experts, size_t(64) << 20,
            [&](int l, int e) { return cp->expert_payload(l, e); }, nullptr);
        mtp_cache = std::make_unique<MixedExpertCache>(
            c.layers + 1, c.experts, c.hidden, c.expert_ff, c.experts, size_t(64) << 20,
            [&](int l, int e) { return cp->expert_payload(l, e); }, nullptr);
        std::vector<int> all_exp(size_t(c.experts));
        for (int e = 0; e < c.experts; ++e) all_exp[size_t(e)] = e;
        for (int l = 0; l < c.layers; ++l) {
            (void) trunk_cache->prepare(l, all_exp);
            trunk_cache->wait_misses();
        }
        (void) mtp_cache->prepare(c.layers, all_exp);
        mtp_cache->wait_misses();
    }
};

struct RunOutputs {
    std::vector<std::vector<float>> step_logits;
    std::vector<int> mtp_tokens;
    std::vector<float> mtp_confs;
    bool full_fail = false;
    bool mtp_fail = false;
    bool decode_disabled = false;
    size_t full_execs = 0;
    size_t mtp_execs = 0;
};

static RunOutputs run_decode_model_sequence(const std::string & gguf_path, bool inject_oom) {
    TinyModelFixture fix(gguf_path, 4096);

    auto & hooks = tqllm::flashnext::graph_test_hooks();
    hooks = tqllm::flashnext::GraphTestHooks{};
    hooks.force_layer_graphs = true;
    if (inject_oom) {
        hooks.fail_full_step_oom = 1;
        hooks.fail_decode_graph_oom = 1;
        hooks.fail_mtp_graph_oom = 1;
    }

    DecodeModel m(*fix.cp, fix.fx, *fix.trunk_cache, 512);
    m.mtp_experts = fix.mtp_cache.get();

    RunOutputs out;
    // Prefill 4 tokens so position > 0.
    (void) m.step({1, 2, 3, 4});
    cudaDeviceSynchronize();
    m.set_spec(true);

    // 4 single-token decode steps (triggers full_graphs + g_decode_graphs).
    for (int i = 0; i < 4; ++i) {
        auto d = m.step({5 + i});
        cudaDeviceSynchronize();
        check(cudaGetLastError() == cudaSuccess, "DecodeModel step(n=1): cudaGetLastError == cudaSuccess");
        out.step_logits.push_back(d->get());
    }

    // 4 verify-width steps (n=4) (triggers n=4 full_graphs + g_decode_graphs).
    for (int i = 0; i < 4; ++i) {
        auto d = m.step({10 + i, 11 + i, 12 + i, 13 + i});
        cudaDeviceSynchronize();
        check(cudaGetLastError() == cudaSuccess, "DecodeModel step(n=4): cudaGetLastError == cudaSuccess");
        out.step_logits.push_back(d->get());
    }

    // MTP catch-up / draft steps (n=4 then n=1 x3).
    {
        const int tok = m.mtp_batch({1, 2, 3, 4}, m.res_keep->p);
        cudaDeviceSynchronize();
        check(cudaGetLastError() == cudaSuccess, "DecodeModel mtp_batch(n=4): cudaGetLastError == cudaSuccess");
        out.mtp_tokens.push_back(tok);
        out.mtp_confs.push_back(m.draft_conf);
    }
    for (int i = 0; i < 3; ++i) {
        const int tok = m.mtp_batch({20 + i}, m.mtp_h->p);
        cudaDeviceSynchronize();
        check(cudaGetLastError() == cudaSuccess, "DecodeModel mtp_batch(n=1): cudaGetLastError == cudaSuccess");
        out.mtp_tokens.push_back(tok);
        out.mtp_confs.push_back(m.draft_conf);
    }

    out.full_fail = m.full_graphs.disabled();
    out.mtp_fail = m.mtp_graphs.disabled();
    out.decode_disabled = is_decode_graphs_disabled(m.graph_owner);
    out.full_execs = m.full_graphs.exec_count();
    out.mtp_execs = m.mtp_graphs.exec_count();

    hooks = tqllm::flashnext::GraphTestHooks{};
    return out;
}

static void test_graph_buckets_and_lru(const std::string & gguf_path) {
    constexpr int kCap = 36864;
    TinyModelFixture fix(gguf_path, kCap);

    auto run_ladder = [&](bool eager_only, size_t max_execs_cap, int max_ti, size_t & full_execs_out, size_t & mtp_execs_out,
                          std::vector<std::vector<float>> & logits_out, std::vector<int> & mtp_toks_out) {
        auto & hooks = tqllm::flashnext::graph_test_hooks();
        hooks = tqllm::flashnext::GraphTestHooks{};
        hooks.force_layer_graphs = !eager_only;
        hooks.max_graph_execs = max_execs_cap;

        DecodeModel m(*fix.cp, fix.fx, *fix.trunk_cache, kCap);
        m.mtp_experts = fix.mtp_cache.get();
        if (eager_only) {
            m.full_graphs.set_disabled(true);
            m.mtp_graphs.set_disabled(true);
        }

        const int targets[] = {128, 1500, 5000, 34000};
        for (int ti = 0; ti < max_ti; ++ti) {
            const int target = targets[ti];
            m.set_spec(false);
            while (m.position < target) {
                const int chunk = std::min(250, target - m.position);
                std::vector<int> ptoks(static_cast<size_t>(chunk), 0);
                for (int i = 0; i < chunk; ++i) ptoks[size_t(i)] = (m.position + i) % 64;
                (void) m.step(ptoks);
            }
            cudaDeviceSynchronize();
            m.set_spec(true);
            for (int i = 0; i < 4; ++i) {
                auto d = m.step({(target + i) % 64});
                cudaDeviceSynchronize();
                check(cudaGetLastError() == cudaSuccess, "ladder step(n=1): cudaGetLastError == cudaSuccess");
                logits_out.push_back(d->get());
            }
            for (int i = 0; i < 3; ++i) {
                auto d = m.step({1, 2, 3, 4});
                cudaDeviceSynchronize();
                check(cudaGetLastError() == cudaSuccess, "ladder step(n=4): cudaGetLastError == cudaSuccess");
                logits_out.push_back(d->get());
            }
            for (int n_mtp : {1, 2, 3}) {
                std::vector<int> mtoks(static_cast<size_t>(n_mtp), 0);
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < n_mtp; ++j) mtoks[static_cast<size_t>(j)] = (target + i + j) % 64;
                    const int tok = m.mtp_batch(mtoks, m.res_keep->p);
                    cudaDeviceSynchronize();
                    check(cudaGetLastError() == cudaSuccess,
                          "ladder mtp_batch(n=" + std::to_string(n_mtp) + "): cudaGetLastError == cudaSuccess");
                    mtp_toks_out.push_back(tok);
                }
            }
        }
        full_execs_out = m.full_graphs.exec_count();
        mtp_execs_out = m.mtp_graphs.exec_count();
        hooks = tqllm::flashnext::GraphTestHooks{};
    };

    size_t g_full = 0, g_mtp = 0, e_full = 0, e_mtp = 0, lru_full = 0, lru_mtp = 0;
    std::vector<std::vector<float>> g_logits, e_logits, lru_logits;
    std::vector<int> g_mtp_toks, e_mtp_toks, lru_mtp_toks;
    run_ladder(false, 0, 4, g_full, g_mtp, g_logits, g_mtp_toks);
    run_ladder(true, 0, 4, e_full, e_mtp, e_logits, e_mtp_toks);
    run_ladder(false, 2, 3, lru_full, lru_mtp, lru_logits, lru_mtp_toks);

    check(g_full > 0 && g_full <= 16,
          "ladder full_graphs.execs bounded <= 16 (got " + std::to_string(g_full) + ")");
    check(g_mtp >= 3 && g_mtp <= 4,
          "ladder mtp_graphs.execs bounded in [3, 4] (got " + std::to_string(g_mtp) + ")");
    check(lru_full == 2 && lru_mtp == 2,
          "LRU eviction cap=2 bounds full_graphs (" + std::to_string(lru_full) +
          ") and mtp_graphs (" + std::to_string(lru_mtp) + ")");
    check(g_logits.size() == e_logits.size() && lru_logits.size() <= e_logits.size(), "ladder logits count match");
    for (size_t i = 0; i < g_logits.size(); ++i) {
        const bool same = g_logits[i].size() == e_logits[i].size() &&
            std::memcmp(g_logits[i].data(), e_logits[i].data(), g_logits[i].size() * sizeof(float)) == 0;
        check(same, "ladder step " + std::to_string(i) + " logits bit-identical graph vs eager");
    }
    for (size_t i = 0; i < lru_logits.size(); ++i) {
        const bool lru_same = lru_logits[i].size() == e_logits[i].size() &&
            std::memcmp(lru_logits[i].data(), e_logits[i].data(), lru_logits[i].size() * sizeof(float)) == 0;
        check(lru_same, "LRU cap=2 step " + std::to_string(i) + " logits bit-identical vs eager");
    }
    check(g_mtp_toks == e_mtp_toks, "ladder MTP tokens 100% identical graph vs eager");
    check(lru_mtp_toks.size() <= e_mtp_toks.size() &&
          std::equal(lru_mtp_toks.begin(), lru_mtp_toks.end(), e_mtp_toks.begin()),
          "LRU cap=2 MTP tokens 100% identical vs eager");
}

static void test_epoch_invalidation_and_keep_request_graphs(const std::string & gguf_path) {
    TinyModelFixture fix(gguf_path, 4096);
    auto & cp = *fix.cp;

    auto & hooks = tqllm::flashnext::graph_test_hooks();
    hooks = tqllm::flashnext::GraphTestHooks{};
    hooks.force_layer_graphs = true;

    DecodeModel m(cp, fix.fx, *fix.trunk_cache, 512);
    m.mtp_experts = fix.mtp_cache.get();
    DecodeModel ref(cp, fix.fx, *fix.trunk_cache, 512);
    ref.mtp_experts = fix.mtp_cache.get();
    ref.full_graphs.set_disabled(true);
    ref.mtp_graphs.set_disabled(true);

    auto bits_eq = [](const std::vector<float> & a, const std::vector<float> & b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };

    // 1. Mid-request kv_epoch bump right after warmup step 1 must invalidate warmed_tags before first capture.
    (void) m.step({1, 2, 3, 4});
    cudaDeviceSynchronize();
    m.set_spec(true);
    (void) m.step({5});
    cudaDeviceSynchronize();
    check(m.full_graphs.exec_count() == 0 && m.full_graphs.warmed_tags.size() == 1,
          "epoch test: first decode step warms full_graphs without capturing");
    ++cp.rt.kv_epoch;
    (void) m.step({6});
    cudaDeviceSynchronize();
    check(m.full_graphs.exec_count() == 0 && m.full_graphs.warmed_tags.size() == 1,
          "epoch test: mid-request kv_epoch bump clears warmed_tags and requires fresh warmup");
    (void) m.step({7});
    cudaDeviceSynchronize();
    check(m.full_graphs.exec_count() == 1,
          "epoch test: step after fresh warmup captures full_graphs");
    for (int i = 0; i < 3; ++i) {
        (void) m.mtp_batch({10 + i}, m.res_keep->p);
        cudaDeviceSynchronize();
    }
    check(m.mtp_graphs.exec_count() >= 1, "epoch test: mtp_graphs captured before bank_epoch bump");

    // 2. Bump bank_epoch: next step must invalidate old execs and re-warm (0 live execs), then recapture cleanly.
    ++cp.rt.bank_epoch;
    (void) m.step({20});
    cudaDeviceSynchronize();
    check(m.full_graphs.exec_count() == 0 && m.full_graphs.warmed_tags.size() == 1,
          "epoch test: bank_epoch bump clears full_graphs execs and triggers fresh warmup");
    (void) m.step({21});
    cudaDeviceSynchronize();
    check(m.full_graphs.exec_count() == 1,
          "epoch test: full_graphs recaptures cleanly on step after fresh warmup");

    (void) m.mtp_batch({22}, m.res_keep->p);
    cudaDeviceSynchronize();
    check(m.mtp_graphs.exec_count() == 0,
          "epoch test: bank_epoch bump clears mtp_graphs execs and triggers fresh warmup");
    (void) m.mtp_batch({23}, m.res_keep->p);
    cudaDeviceSynchronize();
    check(m.mtp_graphs.exec_count() == 1,
          "epoch test: mtp_graphs recaptures cleanly on step after fresh warmup");

    // 3. Between requests, kv_epoch advancing with unchanged buffers preserves kept graphs and matches eager bit-for-bit.
    const uint64_t full_caps_before = m.full_graphs.runner.stats().captures;
    const uint64_t mtp_caps_before = m.mtp_graphs.step_runner.stats().captures;
    ++cp.rt.kv_epoch;
    m.reset_for_request();
    ref.reset_for_request();
    ref.full_graphs.set_disabled(true);
    ref.mtp_graphs.set_disabled(true);
    check(m.full_graphs.exec_count() == 1 && m.mtp_graphs.exec_count() == 1,
          "epoch test: reset_for_request keeps full_graphs and mtp_graphs across inter-request kv_epoch bump");

    (void) m.step({1, 2, 3, 4});
    (void) ref.step({1, 2, 3, 4});
    cudaDeviceSynchronize();
    m.set_spec(true);
    ref.set_spec(true);
    const uint64_t full_replays_before = m.full_graphs.runner.stats().replays;
    for (int i = 0; i < 2; ++i) {
        auto gm = m.step({30 + i});
        auto gr = ref.step({30 + i});
        cudaDeviceSynchronize();
        check(cudaGetLastError() == cudaSuccess && bits_eq(gm->get(), gr->get()),
              "epoch test: kept full_graphs request 2 step " + std::to_string(i) + " matches eager bit-for-bit");
    }
    check(m.full_graphs.runner.stats().replays > full_replays_before &&
              m.full_graphs.runner.stats().captures <= full_caps_before + 1,
          "epoch test: kept full_graphs replays on next request without clearing");

    // Prompt MTP catch-up (sets mtp_att.len > 0), then replay kept MTP graph via both mtp_batch and mtp_batch_async.
    (void) m.mtp_batch({1, 2, 3}, m.res_keep->p, 0);
    (void) ref.mtp_batch({1, 2, 3}, ref.res_keep->p, 0);
    cudaDeviceSynchronize();
    const uint64_t mtp_replays_before = m.mtp_graphs.step_runner.stats().replays;
    const int mt_sync = m.mtp_batch({32}, m.res_keep->p);
    const float mc_sync = m.draft_conf;
    const int rt_sync = ref.mtp_batch({32}, ref.res_keep->p);
    const float rc_sync = ref.draft_conf;
    cudaDeviceSynchronize();
    check(cudaGetLastError() == cudaSuccess && mt_sync == rt_sync &&
              std::memcmp(&mc_sync, &rc_sync, sizeof(float)) == 0,
          "epoch test: kept mtp_batch replay matches eager bit-for-bit");
    check(m.mtp_graphs.step_runner.stats().replays > mtp_replays_before &&
              m.mtp_graphs.step_runner.stats().captures == mtp_caps_before,
          "epoch test: kept mtp_graphs replays on next request without recapturing");

    const uint64_t mtp_replays_async = m.mtp_graphs.step_runner.stats().replays;
    check(m.mtp_batch_async({33}, m.res_keep->p), "epoch test: mtp_batch_async replays kept MTP graph");
    const int mt_async = m.mtp_batch_end();
    const float mc_async = m.draft_conf;
    const int rt_async = ref.mtp_batch({33}, ref.res_keep->p);
    const float rc_async = ref.draft_conf;
    cudaDeviceSynchronize();
    check(cudaGetLastError() == cudaSuccess && mt_async == rt_async &&
              std::memcmp(&mc_async, &rc_async, sizeof(float)) == 0 &&
              m.mtp_graphs.step_runner.stats().replays == mtp_replays_async + 1,
          "epoch test: mtp_batch_async matches eager bit-for-bit and counts 1 replay");

    // Mid-request kv_epoch bump makes mtp_batch_async decline cleanly without mutating live execs/stats.
    const uint64_t replays_before_miss = m.mtp_graphs.step_runner.stats().replays;
    ++cp.rt.kv_epoch;
    check(!m.mtp_batch_async({34}, m.res_keep->p) && m.mtp_graphs.exec_count() == 1 &&
              m.mtp_graphs.step_runner.stats().replays == replays_before_miss,
          "epoch test: mtp_batch_async declines on mid-request kv_epoch bump without clearing");
    --cp.rt.kv_epoch;

    // 4. mtp_draft_chain_graph (chain_runner warmup -> capture -> replay) matches eager MTP chain & preserves mtp_att.len.
    {
        const int len0 = m.mtp_att.len;
        std::vector<int> dummy;
        check(!m.mtp_draft_chain_graph(mt_async, 2, dummy, 0.f) && m.mtp_graphs.chain_exec_count() == 0 &&
                  m.mtp_att.len == len0,
              "epoch test: first mtp_draft_chain_graph warms up cleanly");

        auto eager_chain2 = [&](int d1) {
            std::vector<int> out;
            int cur = d1;
            for (int st = 0; st < 2; ++st) {
                cur = ref.mtp_batch({cur}, ref.mtp_h->p);
                out.push_back(cur);
            }
            ref.mtp_att.len -= 2;
            cudaDeviceSynchronize();
            return out;
        };

        std::vector<int> cap_out;
        check(m.mtp_draft_chain_graph(mt_async, 2, cap_out, 0.f) && m.mtp_graphs.chain_exec_count() == 1 &&
                  m.mtp_att.len == len0,
              "epoch test: second mtp_draft_chain_graph captures chain_runner and preserves mtp_att.len");
        const auto ref_cap = eager_chain2(rt_async);
        check(cudaGetLastError() == cudaSuccess && cap_out == ref_cap,
              "epoch test: mtp_draft_chain_graph capture matches eager chain bit-for-bit");

        // Advance both models by one MTP batch so mtp_h matches, then verify chain_runner replay via try_replay.
        const int next_d = m.mtp_batch({35}, m.res_keep->p);
        const int next_r = ref.mtp_batch({35}, ref.res_keep->p);
        cudaDeviceSynchronize();
        const int len1 = m.mtp_att.len;
        std::vector<int> rep_out;
        check(m.mtp_draft_chain_graph(next_d, 2, rep_out, 0.f) &&
                  m.mtp_graphs.chain_runner.stats().replays >= 1 && m.mtp_att.len == len1,
              "epoch test: third mtp_draft_chain_graph replays via chain_runner");
        const auto ref_rep = eager_chain2(next_r);
        check(cudaGetLastError() == cudaSuccess && rep_out == ref_rep && next_d == next_r,
              "epoch test: mtp_draft_chain_graph replay matches eager chain bit-for-bit");
    }

    // 5. accept / accept_overlapped (accept_graphs capture + replay) matches un-speculated eager steps bit-for-bit.
    {
        // Block 1 runs eager n=4 warmup (4-row saved buffers) -> accept(2) captures 1st entry.
        // Block 2 runs full_graphs n=4 capture (grows saved buffers to kMaxN) -> accept_overlapped(2) captures steady-state parity B.
        // Block 3 runs full_graphs n=4 replay (steady-state parity A) -> accept_overlapped(2) captures steady-state parity A.
        // Block 4 runs full_graphs n=4 replay (back to steady-state parity B) -> accept_overlapped(2) MUST replay!
        const std::vector<int> blocks[4] = {
            {10, 11, 12, 13}, {14, 15, 16, 17}, {18, 19, 20, 21}, {22, 23, 24, 25},
        };
        for (int b = 0; b < 4; ++b) {
            auto mb = m.step(blocks[b]);
            (void) mb;
            if (b == 0) {
                m.accept(2);
            } else {
                m.accept_overlapped(2);
                m.join_accept();
            }
            auto rb = ref.step({blocks[b][0], blocks[b][1]});
            (void) rb;
            cudaDeviceSynchronize();
            check(m.position == ref.position,
                  "epoch test: accept block " + std::to_string(b) + " aligns position with eager");
        }
        check(m.accept_graphs.plan().live_count() >= 2 && m.accept_graphs.stats().replays >= 1,
              "epoch test: accept / accept_overlapped captures and replays accept_graphs cleanly");

        auto m_after = m.step({40});
        auto r_after = ref.step({40});
        cudaDeviceSynchronize();
        check(cudaGetLastError() == cudaSuccess && bits_eq(m_after->get(), r_after->get()),
              "epoch test: step after accept + accept_overlapped matches eager bit-for-bit");
    }

    // 6. OOM disable followed by reset_for_request() re-enables both full_graphs and mtp_graphs.
    {
        hooks.fail_full_step_oom = 1;
        hooks.fail_mtp_graph_oom = 1;
        ++cp.rt.bank_epoch;
        (void) m.step({41});
        (void) m.step({42});  // warms then triggers OOM disable
        (void) m.mtp_batch({43}, m.res_keep->p);
        (void) m.mtp_batch({44}, m.res_keep->p);  // warms then triggers OOM disable
        cudaDeviceSynchronize();
        check(m.full_graphs.disabled() && m.mtp_graphs.disabled(),
              "epoch test: injected OOM disables full_graphs and mtp_graphs");

        m.reset_for_request();
        check(!m.full_graphs.disabled() && !m.mtp_graphs.disabled(),
              "epoch test: reset_for_request re-enables full_graphs and mtp_graphs after OOM disable");
        (void) m.step({1, 2, 3, 4});
        cudaDeviceSynchronize();
        m.set_spec(true);
        (void) m.step({45});
        (void) m.step({46});
        cudaDeviceSynchronize();
        check(m.full_graphs.exec_count() == 1 && !m.full_graphs.disabled(),
              "epoch test: re-enabled full_graphs recaptures cleanly on new request");
    }

    hooks = tqllm::flashnext::GraphTestHooks{};
}

// End-to-end DecodeModel bit-exact parity for Q6_K token_embd + Q8_0 PLE on GPU (step, full-step graph,
// mtp_batch, mtp_draft_chain_graph, step_multi, mtp_batch_multi) against pure host-gather reference.
static void test_gpu_embd_ple_decode_model_parity(const std::string & gguf_path) {
    TinyModelFixture gpu_fix(gguf_path, 4096, /*enable_gpu_embd=*/true, /*enable_gpu_ple=*/true);
    TinyModelFixture ref_fix(gguf_path, 4096, /*enable_gpu_embd=*/false, /*enable_gpu_ple=*/false);
    check(gpu_fix.cp->gpu_embd() != nullptr && gpu_fix.cp->gpu_embd_type() == tqllm::GGML_Q6_K,
          "gpu embd+ple parity: Q6_K token_embd active on GPU");
    check(gpu_fix.cp->gpu_ple() != nullptr && gpu_fix.cp->gpu_ple_type() == tqllm::GGML_Q8_0,
          "gpu embd+ple parity: Q8_0 PLE mapped to GPU");
    check(ref_fix.cp->gpu_embd() == nullptr && ref_fix.cp->gpu_ple() == nullptr,
          "gpu embd+ple parity: host reference has GPU embd and PLE disabled");

    auto & hooks = tqllm::flashnext::graph_test_hooks();
    hooks = tqllm::flashnext::GraphTestHooks{};
    hooks.force_layer_graphs = true;

    DecodeModel gm(*gpu_fix.cp, gpu_fix.fx, *gpu_fix.trunk_cache, 512);
    gm.mtp_experts = gpu_fix.mtp_cache.get();
    DecodeModel rm(*ref_fix.cp, ref_fix.fx, *ref_fix.trunk_cache, 512);
    rm.mtp_experts = ref_fix.mtp_cache.get();
    rm.full_graphs.set_disabled(true);
    rm.mtp_graphs.set_disabled(true);

    auto bits_eq = [](const std::vector<float> & a, const std::vector<float> & b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };

    // Prefill + eager/captured decode n=1 & verify n=4.
    // Read gm output before calling rm.step() because both DecodeModels share the thread's bump arena (g_arena).
    {
        const auto gv = gm.step({1, 2, 3, 4})->get();
        const auto rv = rm.step({1, 2, 3, 4})->get();
        check(bits_eq(gv, rv), "gpu embd+ple parity: prefill n=4 bit-identical");
    }
    gm.set_spec(true);
    rm.set_spec(true);
    for (int i = 0; i < 3; ++i) {
        const auto gv = gm.step({5 + i})->get();
        const auto rv = rm.step({5 + i})->get();
        check(bits_eq(gv, rv),
              "gpu embd+ple parity: decode n=1 step " + std::to_string(i) + " bit-identical");
    }
    for (int i = 0; i < 3; ++i) {
        const auto gv = gm.step({10 + i, 11 + i, 12 + i, 13 + i})->get();
        const auto rv = rm.step({10 + i, 11 + i, 12 + i, 13 + i})->get();
        check(bits_eq(gv, rv),
              "gpu embd+ple parity: verify n=4 step " + std::to_string(i) + " bit-identical");
    }
    check(gm.full_graphs.exec_count() >= 2, "gpu embd+ple parity: captured full-step graphs for n=1 and n=4");

    // MTP batch + warmup / capture / replay of mtp_draft_chain_graph (tau == 0) and early-exit mtp_batch_graph (tau > 0).
    gpu_fix.cp->run.draft_tau = 0.f;
    ref_fix.cp->run.draft_tau = 0.f;
    for (int r = 0; r < 3; ++r) {
        const std::vector<int> mtoks = {1 + r, 2 + r, 3 + r, 4 + r};
        const int gt0 = gm.mtp_batch(mtoks, gm.res_keep->p);
        const auto g_drafts = gm.mtp_drafts(gt0, 3);
        const int rt0 = rm.mtp_batch(mtoks, rm.res_keep->p);
        const auto r_drafts = rm.mtp_drafts(rt0, 3);
        cudaDeviceSynchronize();
        check(gt0 == rt0, "gpu embd+ple parity: mtp_batch round " + std::to_string(r) + " bit-identical");
        check(g_drafts == r_drafts,
              "gpu embd+ple parity: mtp_drafts round " + std::to_string(r) + " matches host eager chain");
    }
    check(gm.mtp_graphs.chain_exec_count() >= 1,
          "gpu embd+ple parity: captured and replayed mtp_draft_chain_graph");
    {
        const size_t chain_before = gm.mtp_graphs.chain_exec_count();
        gpu_fix.cp->run.draft_tau = 0.88f;
        ref_fix.cp->run.draft_tau = 0.88f;
        const int gt_tau = gm.mtp_batch({4, 5, 6, 7}, gm.res_keep->p);
        const float g_conf_tau = gm.draft_conf;
        const auto gd_tau = gm.mtp_drafts(gt_tau, 4);
        const int rt_tau = rm.mtp_batch({4, 5, 6, 7}, rm.res_keep->p);
        const float r_conf_tau = rm.draft_conf;
        const auto rd_tau = rm.mtp_drafts(rt_tau, 4);
        cudaDeviceSynchronize();
        check(gt_tau == rt_tau && std::memcmp(&g_conf_tau, &r_conf_tau, sizeof(float)) == 0 &&
              gd_tau == rd_tau && gm.mtp_graphs.chain_exec_count() == chain_before,
              "gpu embd+ple parity: draft_tau > 0 skips unrolled chain graph and matches host early-exit + conf");
        gpu_fix.cp->run.draft_tau = 0.f;
        ref_fix.cp->run.draft_tau = 0.f;
    }

    // Batched multi-sequence step_multi + mtp_batch_multi bit-exact parity.
    DecodeModel gm2(*gpu_fix.cp, gpu_fix.fx, *gpu_fix.trunk_cache, 512);
    gm2.mtp_experts = gpu_fix.mtp_cache.get();
    DecodeModel rm2(*ref_fix.cp, ref_fix.fx, *ref_fix.trunk_cache, 512);
    rm2.mtp_experts = ref_fix.mtp_cache.get();
    (void) gm2.step({2, 4, 6, 8});
    (void) rm2.step({2, 4, 6, 8});
    gm2.set_spec(true);
    rm2.set_spec(true);
    cudaDeviceSynchronize();
    for (int i = 0; i < 3; ++i) {
        const std::vector<std::vector<int>> btoks = {{20 + i, 21 + i}, {30 + i, 31 + i}};
        const auto gv = gm.step_multi({&gm, &gm2}, btoks)->get();
        const auto rv = rm.step_multi({&rm, &rm2}, btoks)->get();
        check(bits_eq(gv, rv),
              "gpu embd+ple parity: step_multi round " + std::to_string(i) + " bit-identical");
        const auto g_mt = gm.mtp_batch_multi({&gm, &gm2}, btoks, {gm.res_keep->p, gm2.res_keep->p});
        const auto r_mt = rm.mtp_batch_multi({&rm, &rm2}, btoks, {rm.res_keep->p, rm2.res_keep->p});
        cudaDeviceSynchronize();
        check(g_mt == r_mt, "gpu embd+ple parity: mtp_batch_multi round " + std::to_string(i) + " bit-identical");
    }

    // Mid-session release_gpu_embd() + bank_epoch bump must drop old graphs and stay bit-identical via host embd fallback.
    {
        const size_t rel = gpu_fix.cp->release_gpu_embd();
        ++gpu_fix.cp->rt.bank_epoch;
        check(rel > 0 && gpu_fix.cp->gpu_embd() == nullptr, "gpu embd+ple parity: release_gpu_embd freed table");
        const auto gv1 = gm.step({14, 15})->get();
        const auto rv1 = rm.step({14, 15})->get();
        check(bits_eq(gv1, rv1), "gpu embd+ple parity: step after release_gpu_embd bit-identical");
        const int gmt1 = gm.mtp_batch({14, 15}, gm.res_keep->p);
        const int rmt1 = rm.mtp_batch({14, 15}, rm.res_keep->p);
        cudaDeviceSynchronize();
        check(gmt1 == rmt1, "gpu embd+ple parity: mtp_batch after release_gpu_embd bit-identical");
        const std::vector<std::vector<int>> btoks_post = {{25, 26}, {35, 36}};
        const auto gvm = gm.step_multi({&gm, &gm2}, btoks_post)->get();
        const auto rvm = rm.step_multi({&rm, &rm2}, btoks_post)->get();
        check(bits_eq(gvm, rvm), "gpu embd+ple parity: step_multi after release_gpu_embd bit-identical");
        const auto gmm = gm.mtp_batch_multi({&gm, &gm2}, btoks_post, {gm.res_keep->p, gm2.res_keep->p});
        const auto rmm = rm.mtp_batch_multi({&rm, &rm2}, btoks_post, {rm.res_keep->p, rm2.res_keep->p});
        cudaDeviceSynchronize();
        check(gmm == rmm, "gpu embd+ple parity: mtp_batch_multi after release_gpu_embd bit-identical");
    }
    check(cudaGetLastError() == cudaSuccess, "gpu embd+ple parity: no sticky CUDA error");
    hooks = tqllm::flashnext::GraphTestHooks{};
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    tqllm::skip_test_without_mma("qwen4exp-graph-oom");

    test_decode_graphs_unit_oom();
    test_moe_topk_slots_correctness();

    std::printf("unit_oom done (failures=%d)\n", g_failures);
    std::fflush(stdout);
    const std::string gguf_path =
        (std::filesystem::temp_directory_path() / ("tqllm-graph-oom-" + std::to_string(getpid()) + ".gguf")).string();
    struct FileCleanup {
        std::string p;
        ~FileCleanup() { std::filesystem::remove(p); }
    } cleanup{gguf_path};
    write_tiny_qwen4exp_gguf(gguf_path);

    const RunOutputs baseline = run_decode_model_sequence(gguf_path, false);
    const RunOutputs oom_run = run_decode_model_sequence(gguf_path, true);

    check(!baseline.full_fail && !baseline.mtp_fail && !baseline.decode_disabled,
          "Baseline run kept graph capture enabled");
    check(oom_run.full_fail && oom_run.mtp_fail && oom_run.decode_disabled,
          "OOM run marked full_graphs, mtp_graphs, and decode_graphs disabled");
    check(oom_run.full_execs == 0 && oom_run.mtp_execs == 0,
          "OOM run released/leaked no partial graph execs");

    check(baseline.step_logits.size() == oom_run.step_logits.size(), "step_logits count matches");
    for (size_t i = 0; i < baseline.step_logits.size(); ++i) {
        const auto & a = baseline.step_logits[i];
        const auto & b = oom_run.step_logits[i];
        const bool same = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        check(same, "step " + std::to_string(i) + " logits bit-identical between graph and OOM-fallback");
    }

    check(baseline.mtp_tokens == oom_run.mtp_tokens, "MTP draft tokens 100% identical");
    if (baseline.mtp_tokens != oom_run.mtp_tokens) {
        for (size_t i = 0; i < baseline.mtp_tokens.size(); ++i) {
            std::printf("  mtp[%zu]: base=%d (conf=%.6f) oom=%d (conf=%.6f)\n",
                        i, baseline.mtp_tokens[i], baseline.mtp_confs[i],
                        oom_run.mtp_tokens[i], oom_run.mtp_confs[i]);
        }
    }
    check(baseline.mtp_confs.size() == oom_run.mtp_confs.size() &&
          std::memcmp(baseline.mtp_confs.data(), oom_run.mtp_confs.data(), baseline.mtp_confs.size() * sizeof(float)) == 0,
          "MTP draft confidences bit-identical");

    const std::string qsa_gguf =
        (std::filesystem::temp_directory_path() / ("tqllm-graph-qsa-" + std::to_string(getpid()) + ".gguf")).string();
    FileCleanup qsa_cleanup{qsa_gguf};
    write_tiny_qwen4exp_gguf(qsa_gguf, true);
    test_graph_buckets_and_lru(qsa_gguf);
    test_epoch_invalidation_and_keep_request_graphs(gguf_path);

    const std::string q6_q8_gguf =
        (std::filesystem::temp_directory_path() / ("tqllm-graph-q6q8-" + std::to_string(getpid()) + ".gguf")).string();
    FileCleanup q6_q8_cleanup{q6_q8_gguf};
    write_tiny_qwen4exp_gguf(q6_q8_gguf, false, tqllm::GGML_Q6_K, tqllm::GGML_Q8_0);
    test_gpu_embd_ple_decode_model_parity(q6_q8_gguf);

    std::printf("qwen4exp-graph-oom: %s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
