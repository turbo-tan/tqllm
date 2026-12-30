// Verifies FlashNextEngine refuses an external packed expert file (TQFNEXP1 / TQFNEXPT) whose row or aux piece
// sizes do not match this card's loader layout, before reading or pinning the pack.
#include "device_caps.hpp"
#include "fn_engine.hpp"
#include "fnt_slots.hpp"
#include "packed_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_failures;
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

void write_tiny_qwen4exp_iq4nl_gguf(const std::string & path) {
    constexpr uint32_t H = 256, HC = 2, HCLR = 16, EXP = 4, TOPK = 2, EFF = 256, SFF = 256;
    constexpr uint32_t AH = 4, AKVH = 1, AD = 128, ROPY = 64;
    constexpr uint32_t KH = 1, VH = 2, SD = 128, CK = 4;
    constexpr uint32_t IH = 4, ID = 128, ITOP = 2048, VOC = 51200;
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

    add2("token_embd.weight", tqllm::GGML_Q4_K, H, VOC, make_quant_bytes(tqllm::GGML_Q4_K, size_t(H) * VOC, rng));
    add2("per_layer_token_embd.weight", tqllm::GGML_BF16, H, 16, make_bf16_pattern(size_t(H) * 16, rng, 0.05f));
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
        add3(p + "ffn_gate_exps.weight", tqllm::GGML_IQ4_NL, H, EFF, EXP, make_quant_bytes(tqllm::GGML_IQ4_NL, size_t(H) * EFF * EXP, rng));
        add3(p + "ffn_up_exps.weight", tqllm::GGML_IQ4_NL, H, EFF, EXP, make_quant_bytes(tqllm::GGML_IQ4_NL, size_t(H) * EFF * EXP, rng));
        add3(p + "ffn_down_exps.weight", tqllm::GGML_IQ4_NL, EFF, H, EXP, make_quant_bytes(tqllm::GGML_IQ4_NL, size_t(EFF) * H * EXP, rng));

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

void write_manifest(const std::string & path, const std::string & gguf, const std::string & pack) {
    std::ofstream out(path);
    out << "gguf=" << gguf << "\n"
        << "experts=" << pack << "\n"
        << "slots=4\n"
        << "drafts=0\n"
        << "chunk=64\n";
    if (!out) throw std::runtime_error("failed to write manifest " + path);
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        path = std::filesystem::temp_directory_path() / ("tqllm-qwen4-packed-" + std::to_string(getpid()));
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::puts("SKIP no CUDA device");
        return 77;
    }

    int integrated = 0;
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0);
    const bool tile_banks = tqllm::flashnext::arch_defaults(tqllm::device_caps().cc, false, integrated).tile_experts;

    TempDir tmp;
    const std::string gguf_path = (tmp.path / "tiny_qwen4_iq4nl.gguf").string();
    write_tiny_qwen4exp_iq4nl_gguf(gguf_path);

    char prog[] = "test-qwen4exp-packed-layout";
    char unused[] = "-";
    std::string gguf_arg = gguf_path;
    char * argv[] = {prog, unused, gguf_arg.data()};
    Checkpoint cp(3, argv);
    const int layers = cp.config.layers;
    const int experts = cp.config.experts;

    const std::string valid_untiled = (tmp.path / "valid_untiled.tqfnexp").string();
    const std::string valid_tiled = (tmp.path / "valid_tiled.tqfnexpt").string();
    const std::string bad_row_pack = (tmp.path / "bad_row.tqfnexp").string();
    const std::string bad_aux_pack = (tmp.path / "bad_aux.tqfnexp").string();

    tqllm::write_packed_experts(valid_untiled, layers, experts, false, [&](int l, int e) {
        return repack_expert(cp, l, e, false);
    });
    tqllm::write_packed_experts(valid_tiled, layers, experts, true, [&](int l, int e) {
        return repack_expert(cp, l, e, true);
    });
    // On sm_80+ tileable cards, use TQFNEXPT so the old code's untiled size check does not mask the missing layout check.
    tqllm::write_packed_experts(bad_row_pack, layers, experts, tile_banks, [&](int l, int e) {
        auto parts = repack_expert(cp, l, e, tile_banks);
        if (l == 0) {
            const size_t n = parts[4].size();
            parts[4].assign(tile_banks ? n * 2 : n / 2, 0);
        }
        return parts;
    });
    // Keep code size (piece 4) identical to the tileable size and shift aux (piece 5) by +64 bytes.
    tqllm::write_packed_experts(bad_aux_pack, layers, experts, false, [&](int l, int e) {
        auto parts = repack_expert(cp, l, e, false);
        if (l == 0) parts[5].resize(parts[5].size() + 64, 0);
        return parts;
    });

    const std::string m_valid_untiled = (tmp.path / "valid_untiled.tqfn").string();
    const std::string m_valid_tiled = (tmp.path / "valid_tiled.tqfn").string();
    const std::string m_bad_row = (tmp.path / "bad_row.tqfn").string();
    const std::string m_bad_aux = (tmp.path / "bad_aux.tqfn").string();
    write_manifest(m_valid_untiled, gguf_path, valid_untiled);
    write_manifest(m_valid_tiled, gguf_path, valid_tiled);
    write_manifest(m_bad_row, gguf_path, bad_row_pack);
    write_manifest(m_bad_aux, gguf_path, bad_aux_pack);

    FnConfig opts;
    opts.exact = true;

    // 1. Valid untiled TQFNEXP1 pack loads cleanly.
    try {
        tqllm::flashnext::FlashNextEngine eng(m_valid_untiled, 512, 1, opts);
        check(true, "valid untiled TQFNEXP1 pack loads");
    } catch (const std::exception & e) {
        check(false, std::string("valid untiled TQFNEXP1 pack failed: ") + e.what());
    }

    // 2. Valid tiled TQFNEXPT pack loads on sm_80+ and is refused below sm_80.
    try {
        tqllm::flashnext::FlashNextEngine eng(m_valid_tiled, 512, 1, opts);
        check(tile_banks, "valid tiled TQFNEXPT pack matches tile_banks capability");
    } catch (const std::exception & e) {
        const std::string err = e.what();
        check(!tile_banks && err.find("stored tiled (sm_80+ layout)") != std::string::npos,
              std::string("valid tiled TQFNEXPT pack error: ") + err);
    }

    // 3. Mismatched row code piece size must be refused as another card/version layout.
    try {
        tqllm::flashnext::FlashNextEngine eng(m_bad_row, 512, 1, opts);
        check(false, "mismatched row code pack was accepted");
    } catch (const std::exception & e) {
        const std::string err = e.what();
        check(err.find("was written for another card or version") != std::string::npos,
              std::string("mismatched row code pack refused cleanly (got: ") + err + ")");
    }

    // 4. Mismatched aux (scale) piece size must be refused as another card/version layout.
    try {
        tqllm::flashnext::FlashNextEngine eng(m_bad_aux, 512, 1, opts);
        check(false, "mismatched aux piece pack was accepted");
    } catch (const std::exception & e) {
        const std::string err = e.what();
        check(err.find("was written for another card or version") != std::string::npos,
              std::string("mismatched aux piece pack refused cleanly (got: ") + err + ")");
    }

    // 5. Unit check: #716 1856-column IQ4_NL row layout mismatch (4-bit on mma_m16n8 cards vs 8-bit otherwise).
    {
        const int h = 512, ff = 1856;
        const std::vector<char> up(size_t(ff) * h / 32 * 18), down(size_t(h) * ff / 32 * 18);
        const std::array<tqllm::ExpertPayload, 3> p{{
            {tqllm::GGML_IQ4_NL, {up.data(), up.size()}},
            {tqllm::GGML_IQ4_NL, {up.data(), up.size()}},
            {tqllm::GGML_IQ4_NL, {down.data(), down.size()}},
        }};
        const auto want = tqllm::packed_layer_parts(p, h, ff);
        const size_t codes = size_t(h) * ff;
        const bool four = want[4] == codes / 2;
        // IQ4L keeps 1 FP16 scale per 32-weight block; the Q8_0 (I8H) fallback keeps 2 FP16 scales per 32-weight block.
        const size_t scales = codes / 32 * (four ? 2 : 4);
        check(want[4] == (four ? codes / 2 : codes) && want[5] == scales && four == tqllm::has_mma_m16n8(),
              "packed_layer_parts matches IQ4_NL 1856-col capability (data=" + std::to_string(want[4]) +
                  ", aux=" + std::to_string(want[5]) + ", mma=" + std::to_string(tqllm::has_mma_m16n8()) + ")");
        tqllm::PackedExperts pk;
        pk.layers = 1;
        pk.experts = 1;
        pk.sizes.resize(1);
        for (size_t k = 0; k < 6; ++k) pk.sizes[0][k] = want[k];
        auto src = [&](int, int) { return p; };
        bool threw = false;
        try { tqllm::check_packed_layouts(pk, h, ff, src); } catch (const std::runtime_error &) { threw = true; }
        check(!threw, "check_packed_layouts accepts matching IQ4_NL 1856-col layout");
        pk.sizes[0][4] = four ? codes : codes / 2;
        std::string err;
        try { tqllm::check_packed_layouts(pk, h, ff, src); } catch (const std::runtime_error & e) { err = e.what(); }
        check(err.find("was written for another card or version") != std::string::npos,
              "check_packed_layouts refuses opposite IQ4_NL 1856-col layout");
    }

    // 6. Unit check: --split layer rank bounds [lo, hi) ignore unowned layers and check owned layers.
    {
        const int h = 256, ff = 256;
        const std::vector<char> raw(size_t(ff) * h / 32 * 18);
        const std::array<tqllm::ExpertPayload, 3> p{{
            {tqllm::GGML_IQ4_NL, {raw.data(), raw.size()}},
            {tqllm::GGML_IQ4_NL, {raw.data(), raw.size()}},
            {tqllm::GGML_IQ4_NL, {raw.data(), raw.size()}},
        }};
        const auto want = tqllm::packed_layer_parts(p, h, ff);
        tqllm::PackedExperts pk;
        pk.layers = 2;
        pk.experts = 1;
        pk.sizes.resize(2);
        for (size_t k = 0; k < 6; ++k) pk.sizes[0][k] = pk.sizes[1][k] = want[k];
        pk.sizes[0][4] += 64;
        pk.lo = 1;
        pk.hi = 2;
        auto src = [&](int, int) { return p; };
        bool threw = false;
        try { tqllm::check_packed_layouts(pk, h, ff, src); } catch (const std::runtime_error &) { threw = true; }
        check(!threw, "check_packed_layouts ignores mismatch outside [lo, hi)");
        pk.sizes[1][5] += 64;
        std::string err;
        try { tqllm::check_packed_layouts(pk, h, ff, src); } catch (const std::runtime_error & e) { err = e.what(); }
        check(err.find("was written for another card or version") != std::string::npos,
              "check_packed_layouts refuses mismatch inside [lo, hi)");
    }

    // 7. Unit check: slot-format projection (GGML_FNT_SLOTS) mixed with Q4_K uses expert_slot_layout.
    {
        const int h = 512, ff = 512;
        const std::vector<char> q4k(size_t(ff) * (h / 256) * 144, 0);
        const size_t raw_fnt_bytes = size_t(h) * (ff / 512) * (2 + 3 * (512 / 16));
        const std::vector<char> raw_fnt(raw_fnt_bytes, 0);
        const size_t slot_bytes = tqllm::fnt_slot_bytes(h, ff, 3, 512);
        const auto slot = tqllm::fnt_slot(raw_fnt.data(), raw_fnt.size(), tqllm::GGML_FNT3G512, h, ff, slot_bytes);
        const std::array<tqllm::ExpertPayload, 3> p{{
            {tqllm::GGML_Q4_K, {q4k.data(), q4k.size()}},
            {tqllm::GGML_Q4_K, {q4k.data(), q4k.size()}},
            {tqllm::GGML_FNT_SLOTS, {slot.data(), slot.size()}},
        }};
        const auto want = tqllm::packed_layer_parts(p, h, ff);
        check(want[4] == slot_bytes && want[5] == 0, "packed_layer_parts uses expert_slot_layout for GGML_FNT_SLOTS");
        tqllm::PackedExperts pk;
        pk.layers = 1;
        pk.experts = 1;
        pk.sizes.resize(1);
        for (size_t k = 0; k < 6; ++k) pk.sizes[0][k] = want[k];
        auto src = [&](int, int) { return p; };
        bool threw = false;
        try { tqllm::check_packed_layouts(pk, h, ff, src); } catch (const std::runtime_error &) { threw = true; }
        check(!threw, "check_packed_layouts accepts valid mixed Q4_K + FNT_SLOTS layout");
        pk.sizes[0][4] += 16;
        std::string err;
        try { tqllm::check_packed_layouts(pk, h, ff, src); } catch (const std::runtime_error & e) { err = e.what(); }
        check(err.find("was written for another card or version") != std::string::npos,
              "check_packed_layouts refuses shifted mixed Q4_K + FNT_SLOTS layout");
    }

    // 8. Unit check: content-dependent load() formats compared against a real MixedExpertCache bank's stride/aux_stride.
    {
        auto check_bank_format = [&](const char * label, uint32_t type, const std::vector<char> & raw, bool expect_repack_accept) {
            constexpr int h = 256, ff = 256;
            const std::array<tqllm::ExpertPayload, 3> p{{
                {type, {raw.data(), raw.size()}},
                {type, {raw.data(), raw.size()}},
                {type, {raw.data(), raw.size()}},
            }};
            auto src = [&](int, int) { return p; };
            size_t blk = 0;
            std::vector<char> dummy(1 << 20, 0);
            tqllm::MixedExpertCache cache(1, 1, h, ff, 1, size_t(64) << 20, src, nullptr);
            cache.set_prepacked([&](int, int e) { return dummy.data() + size_t(e) * blk; }, false);
            (void) cache.prepare(0, {0});
            for (int k = 0; k < 3; ++k) {
                const auto m = cache.bank_mat(0, k);
                blk += (m.fmt->row_bytes(ff) + m.fmt->aux_row_bytes(ff)) * size_t(h);
            }
            const auto bl = cache.bank_layout(0);
            std::array<size_t, 6> bank{};
            for (size_t k = 0; k < 6; ++k) bank[k] = bl.piece[k];
            const auto want = tqllm::packed_layer_parts(p, h, ff);
            check(want == bank,
                  std::string(label) + ": packed_layer_parts matches bank stride/aux (got " +
                      std::to_string(want[0]) + "+" + std::to_string(want[1]) + ", bank " +
                      std::to_string(bank[0]) + "+" + std::to_string(bank[1]) + ")");
            const auto repacked = repack_expert(p, h, ff, false);
            tqllm::PackedExperts pk;
            pk.layers = 1;
            pk.experts = 1;
            pk.sizes.resize(1);
            for (size_t k = 0; k < 6; ++k) pk.sizes[0][k] = repacked[k].size();
            std::string err;
            try { tqllm::check_packed_layouts(pk, h, ff, src); } catch (const std::runtime_error & e) { err = e.what(); }
            if (expect_repack_accept) {
                check(err.empty(), std::string(label) + ": check_packed_layouts accepts matching repack_expert pack" +
                                       (err.empty() ? "" : " (got: " + err + ")"));
                pk.sizes[0][1] += 64;
                std::string bad_err;
                try { tqllm::check_packed_layouts(pk, h, ff, src); } catch (const std::runtime_error & e) { bad_err = e.what(); }
                check(bad_err.find("was written for another card or version") != std::string::npos,
                      std::string(label) + ": check_packed_layouts refuses shifted aux size");
            } else {
                check(err.find("was written for another card or version") != std::string::npos,
                      std::string(label) + ": check_packed_layouts refuses mismatched repack_expert pack (got: " +
                          (err.empty() ? "accepted" : err) + ")");
            }
        };

        // Q4_0 256x256 with differing block scales (repack_expert produces U4H 32768+8192; zero-probed bank uses W4S 32768+1024).
        {
            const size_t nb = size_t(256) * 256 / 32;
            std::vector<char> raw(nb * 18, 0);
            for (size_t b = 0; b < nb; ++b) {
                const uint16_t d = uint16_t(0x3000 + (b % 256));
                std::memcpy(raw.data() + b * 18, &d, 2);
            }
            check_bank_format("Q4_0 differing scales", tqllm::GGML_Q4_0, raw, false);
        }
        // Q4_0 256x256 with uniform non-zero scales per 128-group (both bank and repack_expert use W4S 32768+1024).
        {
            const size_t nb = size_t(256) * 256 / 32;
            std::vector<char> raw(nb * 18, 0);
            for (size_t b = 0; b < nb; ++b) {
                const uint16_t d = uint16_t(0x3000 + (b / 4) % 256);
                std::memcpy(raw.data() + b * 18, &d, 2);
            }
            check_bank_format("Q4_0 uniform scales", tqllm::GGML_Q4_0, raw, true);
        }
        // FP8T 256x256 (memcmp checks per-row scale consistency only; layout is 65536+1024).
        {
            const size_t nb = size_t(256) * (256 / 128);
            std::vector<char> raw(nb * 132, 0);
            for (size_t r = 0; r < 256; ++r) {
                const float sc = 0.01f * float(r + 1);
                for (size_t b = 0; b < 2; ++b) std::memcpy(raw.data() + (r * 2 + b) * 132, &sc, 4);
            }
            check_bank_format("FP8T uniform row scales", tqllm::GGML_FP8T, raw, true);
        }
        // NVFP4G 256x256 (memcmp checks per-row global scale consistency only; layout is 32768+5120).
        {
            const size_t nb = size_t(256) * (256 / 128);
            std::vector<char> raw(nb * 76, 0);
            for (size_t r = 0; r < 256; ++r) {
                const float sc = 0.02f * float(r + 1);
                for (size_t b = 0; b < 2; ++b) std::memcpy(raw.data() + (r * 2 + b) * 76, &sc, 4);
            }
            check_bank_format("NVFP4G uniform row scales", tqllm::GGML_NVFP4G, raw, true);
        }
    }

    std::printf("%d failure(s)\n", g_failures);
    return g_failures ? 1 : 0;
}
