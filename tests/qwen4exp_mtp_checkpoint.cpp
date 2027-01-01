#include "fn_checkpoint.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {
template<class T>
void put(std::vector<char> & bytes, T value) {
    const auto * p = reinterpret_cast<const char *>(&value);
    bytes.insert(bytes.end(), p, p + sizeof(value));
}

void text(std::vector<char> & bytes, const std::string & value) {
    put<uint64_t>(bytes, value.size());
    bytes.insert(bytes.end(), value.begin(), value.end());
}

void write_fixture(const std::string & path, bool sidecar) {
    const std::pair<const char *, uint32_t> metadata[] = {
        {"block_count", 1}, {"embedding_length", 64}, {"expert_count", 2}, {"expert_used_count", 1},
        {"expert_feed_forward_length", 32}, {"expert_shared_feed_forward_length", 32},
        {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 16},
        {"attention.layer_norm_rms_epsilon", 1}, {"ssm.group_count", 1}, {"ssm.time_step_rank", 1},
        {"ssm.state_size", 32}, {"ssm.conv_kernel", 4}, {"attention.head_count", 2},
        {"attention.head_count_kv", 1}, {"attention.key_length", 32}, {"rope.dimension_count", 32},
        {"rope.freq_base", 10000}, {"ssm.inner_size", 2},
    };
    std::vector<char> header = {'G', 'G', 'U', 'F'};
    put<uint32_t>(header, 3);
    put<uint64_t>(header, sidecar ? 3 : 2);
    put<uint64_t>(header, sidecar ? 0 : std::size(metadata) + 1);
    uint64_t payload_bytes = 0;
    if (sidecar) {
        for (const std::string projection : {"gate", "up", "down"}) {
            const bool down = projection == "down";
            text(header, "blk.1.ffn_" + projection + "_exps.weight");
            put<uint32_t>(header, 3);
            put<uint64_t>(header, down ? 32 : 64);
            put<uint64_t>(header, down ? 64 : 32);
            put<uint64_t>(header, down ? 3 : 2);
            put<uint32_t>(header, GGML_BF16);
            put<uint64_t>(header, payload_bytes);
            payload_bytes += 32 * 64 * (down ? 3 : 2) * sizeof(uint16_t);
        }
    } else {
        text(header, "general.architecture");
        put<uint32_t>(header, 8);
        text(header, "qwen4exp");
        for (const auto & [key, value] : metadata) {
            text(header, std::string("qwen4exp.") + key);
            put<uint32_t>(header, 4);
            put<uint32_t>(header, value);
        }
        for (const char * name : {"blk.0.attn_qkv_gate.weight", "blk.0.hc_attn_down_inject.weight"}) {
            text(header, name);
            put<uint32_t>(header, 2);
            put<uint64_t>(header, 64);
            put<uint64_t>(header, 6);
            put<uint32_t>(header, GGML_BF16);
            put<uint64_t>(header, payload_bytes);
            payload_bytes += 6 * 64 * sizeof(uint16_t);
        }
    }
    header.resize((header.size() + 31) / 32 * 32);
    if (sidecar) header.resize(header.size() + payload_bytes);
    else {
        for (size_t i = 0; i < payload_bytes / 2; ++i) put<uint16_t>(header, i % (6 * 64) < 4 * 64 ? 0x3f80 : 0x4000);
    }
    std::ofstream out(path, std::ios::binary);
    require(bool(out.write(header.data(), header.size())), "could not write GGUF fixture");
}

// A wrong expert count in MTP down must be reported before the valid gate or up weights are replaced.
void rejects_incompatible_mtp_before_conversion() {
    const auto prefix = std::filesystem::temp_directory_path() / ("tqllm-mtp-" + std::to_string(getpid()));
    std::string trunk = prefix.string() + "-trunk.gguf", draft = prefix.string() + "-draft.gguf";
    struct Cleanup {
        const std::string & trunk, & draft;
        ~Cleanup() { std::filesystem::remove(trunk); std::filesystem::remove(draft); }
    } cleanup{trunk, draft};
    write_fixture(trunk, false);
    write_fixture(draft, true);
    char program[] = "test-qwen4exp-mtp-checkpoint", unused[] = "-", mtp[] = "--mtp";
    char * args[] = {program, unused, trunk.data(), mtp, draft.data()};
    Checkpoint checkpoint(std::size(args), args);

    std::string error;
    try { checkpoint.requant_mtp_experts_q8(); } catch (const std::runtime_error & e) { error = e.what(); }
    for (const std::string name : {"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight"}) {
        require(checkpoint.file(name).file().tensors.at(name).type == GGML_BF16,
                "converted " + name + " before validating the MTP down shape");
    }
    require(error.find("expert shape differs for blk.1.ffn_down_exps.weight") != std::string::npos,
            "expected a named error for the MTP down shape");
}

void write_shard_with_mtp_fixture(const std::string & path) {
    const std::pair<const char *, uint32_t> metadata[] = {
        {"block_count", 2}, {"nextn_predict_layers", 1}, {"embedding_length", 64}, {"expert_count", 2},
        {"expert_used_count", 1}, {"expert_feed_forward_length", 32}, {"expert_shared_feed_forward_length", 32},
        {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 16},
        {"attention.layer_norm_rms_epsilon", 1}, {"ssm.group_count", 1}, {"ssm.time_step_rank", 1},
        {"ssm.state_size", 32}, {"ssm.conv_kernel", 4}, {"attention.head_count", 2},
        {"attention.head_count_kv", 1}, {"attention.key_length", 32}, {"rope.dimension_count", 32},
        {"rope.freq_base", 10000}, {"ssm.inner_size", 2},
    };
    std::vector<char> header = {'G', 'G', 'U', 'F'};
    put<uint32_t>(header, 3);
    put<uint64_t>(header, 6);
    put<uint64_t>(header, std::size(metadata) + 1);
    uint64_t payload_bytes = 0;
    auto add_tensor = [&](const std::string & name, uint32_t ggml_type, std::initializer_list<uint64_t> dims, uint64_t byte_size) {
        text(header, name);
        put<uint32_t>(header, uint32_t(dims.size()));
        for (uint64_t d : dims) put<uint64_t>(header, d);
        put<uint32_t>(header, ggml_type);
        put<uint64_t>(header, payload_bytes);
        payload_bytes += byte_size;
    };
    text(header, "general.architecture");
    put<uint32_t>(header, 8);
    text(header, "qwen4exp");
    for (const auto & [key, value] : metadata) {
        text(header, std::string("qwen4exp.") + key);
        put<uint32_t>(header, 4);
        put<uint32_t>(header, value);
    }
    // Large trunk tensor (~2 MiB) plus the MTP block's router, merged dense tensor and BF16 experts.
    add_tensor("blk.0.attn_qkv_gate.weight", GGML_BF16, {64, 16384}, 64ULL * 16384 * sizeof(uint16_t));
    add_tensor("blk.1.ffn_gate_inp.weight", GGML_F32, {64, 2}, 64ULL * 2 * sizeof(float));
    add_tensor("blk.1.attn_qkv_gate.weight", GGML_BF16, {64, 6}, 64ULL * 6 * sizeof(uint16_t));
    add_tensor("blk.1.ffn_gate_exps.weight", GGML_BF16, {64, 32, 2}, 64ULL * 32 * 2 * sizeof(uint16_t));
    add_tensor("blk.1.ffn_up_exps.weight", GGML_BF16, {64, 32, 2}, 64ULL * 32 * 2 * sizeof(uint16_t));
    add_tensor("blk.1.ffn_down_exps.weight", GGML_BF16, {32, 64, 2}, 32ULL * 64 * 2 * sizeof(uint16_t));
    header.resize((header.size() + 31) / 32 * 32);
    header.resize(header.size() + payload_bytes);
    std::ofstream out(path, std::ios::binary);
    require(bool(out.write(header.data(), header.size())), "could not write shard+MTP GGUF fixture");
}

// When --mtp points at a full model shard (trunk + blk.N), mtp_bytes() sums only blk.N (Q8-scaled BF16 experts),
// never double-counting split_merged views or trunk weights.
void counts_only_mtp_layer_bytes() {
    const auto prefix = std::filesystem::temp_directory_path() / ("tqllm-mtp-bytes-" + std::to_string(getpid()));
    std::string trunk_only = prefix.string() + "-trunk-only.gguf";
    std::string shard_with_mtp = prefix.string() + "-shard.gguf";
    struct Cleanup {
        const std::string & a, & b;
        ~Cleanup() { std::filesystem::remove(a); std::filesystem::remove(b); }
    } cleanup{trunk_only, shard_with_mtp};
    write_fixture(trunk_only, false);
    write_shard_with_mtp_fixture(shard_with_mtp);

    char program[] = "test-qwen4exp-mtp-checkpoint", unused[] = "-", mtp[] = "--mtp";
    {
        char * args[] = {program, unused, trunk_only.data()};
        Checkpoint cp(std::size(args), args);
        require(!cp.has_mtp && cp.mtp_bytes() == 0, "trunk-only checkpoint must report zero mtp_bytes");
    }
    char * args[] = {program, unused, shard_with_mtp.data(), mtp, shard_with_mtp.data()};
    Checkpoint cp(std::size(args), args);
    require(cp.has_mtp, "expected has_mtp when --mtp points to shard with blk.1");
    const uint64_t expected_experts = 3ULL * (64ULL * 32 * 2 * sizeof(uint16_t)) * 34 / 64;
    const uint64_t expected = 64ULL * 2 * sizeof(float) + 64ULL * 6 * sizeof(uint16_t) + expected_experts;
    require(cp.mtp_bytes() == expected, "mtp_bytes mismatch: got " + std::to_string(cp.mtp_bytes()) + " vs " + std::to_string(expected));
    require(cp.mtp_bytes() < std::filesystem::file_size(shard_with_mtp) / 10, "mtp_bytes must not count trunk file size");
    require(cp.requant_mtp_experts_q8() == 3, "expected 3 MTP BF16 experts requantized to Q8_0");
    require(cp.mtp_bytes() == expected, "mtp_bytes must remain invariant after requant_mtp_experts_q8");
}

// A trunk with its own MTP block (Q8_0 mixer rows as two tensors, which the engine stacks) and an --mtp file with the pair in BF16
void write_mixer_pair(const std::string & path, bool trunk) {
    const std::pair<const char *, uint32_t> metadata[] = {
        {"block_count", 2}, {"nextn_predict_layers", 1}, {"embedding_length", 64}, {"expert_count", 2},
        {"expert_used_count", 1}, {"expert_feed_forward_length", 32}, {"expert_shared_feed_forward_length", 32},
        {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 16},
        {"attention.layer_norm_rms_epsilon", 1}, {"ssm.group_count", 1}, {"ssm.time_step_rank", 1},
        {"ssm.state_size", 32}, {"ssm.conv_kernel", 4}, {"attention.head_count", 2},
        {"attention.head_count_kv", 1}, {"attention.key_length", 32}, {"rope.dimension_count", 32},
        {"rope.freq_base", 10000}, {"ssm.inner_size", 2},
    };
    std::vector<char> b = {'G', 'G', 'U', 'F'};
    put<uint32_t>(b, 3); put<uint64_t>(b, 2); put<uint64_t>(b, trunk ? std::size(metadata) + 1 : 0);
    if (trunk) {
        text(b, "general.architecture"); put<uint32_t>(b, 8); text(b, "qwen4exp");
        for (const auto & [key, value] : metadata) { text(b, std::string("qwen4exp.") + key); put<uint32_t>(b, 4); put<uint32_t>(b, value); }
    }
    uint64_t at = 0;
    for (const auto & [name, rows] : {std::pair<const char *, uint64_t>{"blk.1.hc_attn_down.weight", 16}, {"blk.1.hc_attn_inject.weight", 2}}) {
        text(b, name); put<uint32_t>(b, 2); put<uint64_t>(b, 128); put<uint64_t>(b, rows);
        put<uint32_t>(b, trunk ? GGML_Q8_0 : GGML_BF16); put<uint64_t>(b, at);
        at += (rows * (trunk ? 128 / 32 * 34 : 128 * 2) + 31) / 32 * 32;
    }
    b.resize((b.size() + 31) / 32 * 32 + at);
    std::ofstream out(path, std::ios::binary);
    require(bool(out.write(b.data(), std::streamsize(b.size()))), "could not write the mixer fixture");
}
// "the file stores the merged rows" must not be answered by the stack of a pair that --mtp replaced
void mtp_pair_replaces_stacked_rows() {
    const auto prefix = std::filesystem::temp_directory_path() / ("tqllm-mtp-mixer-" + std::to_string(getpid()));
    std::string trunk = prefix.string() + "-trunk.gguf", draft = prefix.string() + "-draft.gguf";
    struct Cleanup { const std::string & a, & b; ~Cleanup() { std::filesystem::remove(a); std::filesystem::remove(b); } } cleanup{trunk, draft};
    write_mixer_pair(trunk, true); write_mixer_pair(draft, false);
    char program[] = "test-qwen4exp-mtp-checkpoint", unused[] = "-", mtp[] = "--mtp";
    char * one[] = {program, unused, trunk.data()}, * two[] = {program, unused, trunk.data(), mtp, draft.data()};
    Checkpoint alone(std::size(one), one), over(std::size(two), two);
    require(alone.has_tensor("blk.1.hc_attn_down_inject.weight") && !alone.mixer_in_file("blk.1.hc_attn_"), "a stack of two tensors is not a merged tensor in the file");
    require(over.is_bf16("blk.1.hc_attn_down.weight") && over.is_bf16("blk.1.hc_attn_inject.weight"), "--mtp's pair must win");
    require(!over.mixer_in_file("blk.1.hc_attn_"), "the trunk's stacked mixer rows stand in for the pair of --mtp");
}

void rejects_bf16_pair_without_upload(Checkpoint & cp) {
    Device<float> x(64), split(6);
    x.put(std::vector<float>(64, 1.f));
    require(!cp.project_u4h_pair("blk.0.attn_qkv.weight", "blk.0.attn_gate.weight",
                                 x.p, split.p, split.p + 4, 64, 4, 2, 1), "BF16 took the U4H pair kernel");
    require(cp.resident_.empty(), "rejecting the BF16 pair uploaded weights");
}

// Read the halves first, as in warm-up, then request the merged matrix on a one-token step.
void shares_resident_bf16_rows(Checkpoint & cp) {
    const std::string qkv = "blk.0.attn_qkv.weight", gate = "blk.0.attn_gate.weight", merged = "blk.0.attn_qkv_gate.weight";
    Device<float> x(64), split(6), full(6);
    x.put(std::vector<float>(64, 1.f));
    cp.project(qkv, x.p, split.p, 64, 4, 1);
    cp.project(gate, x.p, split.p + 4, 64, 2, 1);
    cp.project(merged, x.p, full.p, 64, 6, 1);
    require(cp.resident_.size() == 1, "the split and merged projections allocated separate weights");
    const auto * base = cp.bf16_device(merged);
    require(cp.bf16_device(qkv) == base && cp.bf16_device(gate) == base + 4 * 64, "BF16 view points to the wrong rows");
    require(full.get() == std::vector<float>{64, 64, 64, 64, 128, 128} && split.get() == full.get(),
            "merged and split BF16 projections differ from the expected rows");
}

void keeps_bf16_rows_of_requantized_parent(Checkpoint & cp) {
    require(cp.requant_hc_mixers_q8() == 2, "expected the HC parent and down view to become Q8_0");
    const std::string inject = "blk.0.hc_attn_inject.weight";
    require(cp.is_bf16(inject), "inject was requantized");
    const auto * w = cp.bf16_device(inject);
    std::vector<uint16_t> rows(2 * 64);
    ck(cudaMemcpy(rows.data(), w, rows.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    require(rows == std::vector<uint16_t>(rows.size(), 0x4000), "inject must use its original BF16 bytes");
}

uint16_t rand_finite_f16(std::mt19937 & rng) {
    const uint32_t u = rng();
    if ((u & 63u) == 0u) return 0u;
    const uint16_t sign = uint16_t((u & 1u) << 15);
    const uint16_t exp = uint16_t((10u + ((u >> 1) % 9u)) << 10);  // normal finite exponents [2^-5, 2^3]
    const uint16_t mant = uint16_t((u >> 8) & 0x3FFu);
    return uint16_t(sign | exp | mant);
}

uint16_t rand_finite_bf16(std::mt19937 & rng) {
    const uint32_t u = rng();
    if ((u & 63u) == 0u) return 0u;
    const uint16_t sign = uint16_t((u & 1u) << 15);
    const uint16_t exp = uint16_t((122u + ((u >> 1) % 10u)) << 7);
    const uint16_t mant = uint16_t((u >> 8) & 0x7Fu);
    return uint16_t(sign | exp | mant);
}

uint16_t f32_to_bf16_rn_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

void fill_typed_table(uint32_t type, int cols, int rows, uint8_t * dst, std::mt19937 & rng) {
    uint64_t blk = 0, bpb = 0;
    require(tqllm::gguf_block_layout(type, blk, bpb) && blk > 0 && (uint64_t(cols) % blk) == 0,
            "fill_typed_table: invalid block layout");
    const size_t nblk = size_t(cols) / size_t(blk);
    const size_t row_bytes = nblk * size_t(bpb);
    for (int r = 0; r < rows; ++r) {
        uint8_t * rp = dst + size_t(r) * row_bytes;
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t * bp = rp + b * size_t(bpb);
            for (size_t j = 0; j < size_t(bpb); ++j) bp[j] = uint8_t(rng() & 0xFFu);
            auto put16 = [](uint8_t * p, uint16_t v) { p[0] = uint8_t(v & 0xFFu); p[1] = uint8_t(v >> 8); };
            if (type == tqllm::GGML_Q5_K || type == tqllm::GGML_Q4_K) {
                put16(bp + 0, rand_finite_f16(rng));
                put16(bp + 2, rand_finite_f16(rng));
            } else if (type == tqllm::GGML_Q6_K) {
                put16(bp + 208, rand_finite_f16(rng));
            } else if (type == tqllm::GGML_Q8_0 || type == tqllm::GGML_Q4_0 || type == tqllm::GGML_IQ4_NL) {
                put16(bp + 0, rand_finite_f16(rng));
            } else if (type == tqllm::GGML_BF16) {
                put16(bp + 0, rand_finite_bf16(rng));
            } else if (type == tqllm::GGML_F16) {
                put16(bp + 0, rand_finite_f16(rng));
            }
        }
    }
}

void stamp_edge_cases(uint32_t type, int cols, uint8_t * row0) {
    auto put16 = [](uint8_t * p, uint16_t v) { p[0] = uint8_t(v & 0xFFu); p[1] = uint8_t(v >> 8); };
    if (type == tqllm::GGML_Q6_K && cols >= 256) {
        // Cover negative/subnormal d, extreme int8 scales {-128,-1,0,1,127}, and all 6-bit qv values {-32..31}.
        put16(row0 + 208, 0xB800u);  // -0.5
        const int8_t sc_vals[16] = {-128, -64, -1, 0, 1, 2, 15, 31, 63, 127, -127, -2, 7, -7, 42, -42};
        for (int i = 0; i < 16; ++i) row0[192 + i] = uint8_t(sc_vals[i]);
        for (int i = 0; i < 128; ++i) row0[i] = uint8_t(((i * 3) & 0x0Fu) | ((((i * 5) + 7) & 0x0Fu) << 4));
        for (int i = 0; i < 64; ++i) row0[128 + i] = uint8_t((i * 0x55u + (i >> 2)) & 0xFFu);
        if (cols >= 512) put16(row0 + 210 + 208, 0x0001u);  // smallest FP16 subnormal
    } else if ((type == tqllm::GGML_Q5_K || type == tqllm::GGML_Q4_K) && cols >= 256) {
        const size_t bpb = (type == tqllm::GGML_Q5_K) ? 176u : 144u;
        put16(row0 + 0, 0x3800u);   // +0.5
        put16(row0 + 2, 0xB400u);   // -0.25
        // Exercise both j < 4 and j >= 4 high-bit scale/min packings: s, m in {0, 1, 15, 16, 48, 63}.
        const uint8_t sc_pat[12] = {0xC0u, 0x41u, 0x8Fu, 0xFFu, 0xC1u, 0x4Fu, 0x80u, 0x3Fu, 0xF0u, 0x1Eu, 0x0Fu, 0xFFu};
        for (int i = 0; i < 12; ++i) row0[4 + i] = sc_pat[i];
        if (cols >= 512) {
            put16(row0 + bpb + 0, 0x0001u);  // subnormal d
            put16(row0 + bpb + 2, 0x8000u);  // -0.0 dm
        }
    } else if (type == tqllm::GGML_Q8_0 && cols >= 32) {
        put16(row0 + 0, 0xB800u);  // -0.5
        for (int i = 0; i < 32; ++i) row0[2 + i] = uint8_t(int8_t(-128 + i * 8));
        if (cols >= 64) {
            put16(row0 + 34, 0x0001u);  // subnormal
            for (int i = 0; i < 32; ++i) row0[36 + i] = uint8_t(int8_t(127 - i * 4));
        }
        if (cols >= 96) put16(row0 + 68, 0x8000u);  // -0.0
    } else if ((type == tqllm::GGML_Q4_0 || type == tqllm::GGML_IQ4_NL) && cols >= 32) {
        put16(row0 + 0, 0xB800u);  // -0.5
        for (int i = 0; i < 16; ++i) row0[2 + i] = uint8_t((i & 0x0Fu) | (((15 - i) & 0x0Fu) << 4));
        if (cols >= 64) {
            put16(row0 + 18, 0x0001u);  // subnormal
            for (int i = 0; i < 16; ++i) row0[20 + i] = uint8_t((((i + 5) & 0x0Fu)) | (((i * 3) & 0x0Fu) << 4));
        }
    } else if (type == tqllm::GGML_BF16 && cols >= 16) {
        const uint16_t edge[8] = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x007Fu, 0x3F80u, 0xBF80u, 0x42C8u};
        for (int i = 0; i < 8; ++i) put16(row0 + size_t(i) * 2, edge[i]);
    } else if (type == tqllm::GGML_F16 && cols >= 16) {
        // Includes exact F16->BF16 half-ULP ties (0x3C04 rounds to even down, 0x3C0C rounds to even up).
        const uint16_t edge[10] = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x03FFu, 0x3C00u, 0xBC00u, 0x3C04u, 0x3C0Cu, 0xBC0Cu};
        for (int i = 0; i < 10; ++i) put16(row0 + size_t(i) * 2, edge[i]);
    }
}

void ple_device_gather_parity() {
    using tqllm::PleHashConfig;
    using tqllm::PleTokenHistory;
    using tqllm_cuda::PleHashDevice;
    for (uint32_t t : {tqllm::GGML_IQ4_NL, tqllm::GGML_Q8_0, tqllm::GGML_Q4_0, tqllm::GGML_BF16, tqllm::GGML_F16})
        require(tqllm_cuda::fn_ple_gpu_type_supported(t), "expected PLE GPU type supported");
    for (uint32_t t : {uint32_t(tqllm::GGML_F32), uint32_t(tqllm::GGML_Q5_K), uint32_t(tqllm::GGML_Q6_K), 999u})
        require(!tqllm_cuda::fn_ple_gpu_type_supported(t), "expected PLE GPU type rejected");

    struct PleShape {
        PleHashConfig cfg;
        int ple_dim;
        int total_rows;
        std::vector<int> hist_lens;
    };
    auto make_shape = [](int ngram, int hpn, int ple_dim) -> PleShape {
        PleHashConfig cfg{};
        cfg.ngram = ngram;
        cfg.heads_per_ngram = hpn;
        cfg.eos = 99;
        cfg.image = 0;
        for (int i = 0; i < ngram; ++i) cfg.multipliers.push_back(uint64_t(13 + i * 16));
        uint64_t off = 0;
        const int nh = (ngram - 1) * hpn;
        for (int hd = 0; hd < nh; ++hd) {
            const uint64_t vs = uint64_t(7 + (hd % 5));
            cfg.offsets.push_back(off);
            cfg.vocab_sizes.push_back(vs);
            off += vs;
        }
        std::vector<int> hl = (ngram == 3) ? std::vector<int>{0, 1, 2, 4, 5, 50}
                                           : std::vector<int>{0, 4, 50};
        return {cfg, ple_dim, int(off), hl};
    };
    const std::vector<PleShape> shapes = {
        make_shape(3, 2, 64),    // compact shape, tests hist_tail EOS at index 0 & 1
        make_shape(5, 4, 128),   // production Qwen4 shape (ple_dim=128, nb=4, 16 heads)
        make_shape(8, 1, 128),   // kMaxPleNgram=8 boundary
    };

    const int max_n = 8;
    constexpr size_t kGuardFloats = 256;
    std::vector<int32_t> pool(60);
    for (int i = 0; i < int(pool.size()); ++i) pool[i] = (i % 7 == 3) ? 99 : (10 + i * 3);
    const std::vector<int> tree_parents = {-1, 0, 0, 1, 2, 2, 4, 3};
    std::mt19937 rng(20260417u);

    for (size_t si = 0; si < shapes.size(); ++si) {
        const auto & sh = shapes[si];
        const auto & cfg = sh.cfg;
        const int ple_dim = sh.ple_dim, total_rows = sh.total_rows;
        const int num_heads = (cfg.ngram - 1) * cfg.heads_per_ngram;
        const size_t max_elems = size_t(max_n) * size_t(num_heads) * size_t(ple_dim);

        uint64_t * d_mult = nullptr, * d_off = nullptr, * d_voc = nullptr;
        ck(cudaMalloc(&d_mult, cfg.multipliers.size() * sizeof(uint64_t)));
        ck(cudaMalloc(&d_off, cfg.offsets.size() * sizeof(uint64_t)));
        ck(cudaMalloc(&d_voc, cfg.vocab_sizes.size() * sizeof(uint64_t)));
        ck(cudaMemcpy(d_mult, cfg.multipliers.data(), cfg.multipliers.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_off, cfg.offsets.data(), cfg.offsets.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_voc, cfg.vocab_sizes.data(), cfg.vocab_sizes.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        const PleHashDevice dcfg{cfg.ngram, cfg.heads_per_ngram, cfg.eos, ple_dim, d_mult, d_off, d_voc};

        int * d_meta = nullptr, * d_toks = nullptr, * d_parents = nullptr;
        float * d_out = nullptr;
        ck(cudaMalloc(&d_meta, tqllm_cuda::kPleMetaInts * sizeof(int)));
        ck(cudaMalloc(&d_toks, max_n * sizeof(int)));
        ck(cudaMalloc(&d_parents, max_n * sizeof(int)));
        ck(cudaMalloc(&d_out, (max_elems + kGuardFloats) * sizeof(float)));

        std::vector<uint8_t> poison_tail(kGuardFloats * sizeof(float), 0xA5u);

        for (uint32_t ple_type : {tqllm::GGML_IQ4_NL, tqllm::GGML_Q8_0, tqllm::GGML_Q4_0, tqllm::GGML_BF16, tqllm::GGML_F16}) {
            uint64_t blk = 0, bpb = 0;
            require(tqllm::gguf_block_layout(ple_type, blk, bpb), "PLE block layout");
            const size_t row_bytes = (size_t(ple_dim) / size_t(blk)) * size_t(bpb);
            void * h_raw = nullptr;
            ck(cudaHostAlloc(&h_raw, size_t(total_rows) * row_bytes, cudaHostAllocMapped));
            auto * table_host = static_cast<uint8_t *>(h_raw);
            fill_typed_table(ple_type, ple_dim, total_rows, table_host, rng);
            // Stamp deterministic edge-case blocks into head 0 rows so every head-0 lookup exercises them.
            for (int r = 0; r < std::min(total_rows, 8); ++r)
                stamp_edge_cases(ple_type, ple_dim, table_host + size_t(r) * row_bytes);
            uint8_t * d_table = nullptr;
            ck(cudaHostGetDevicePointer(&d_table, h_raw, 0));

            for (int hist0 : sh.hist_lens) {
                PleTokenHistory hist(cfg, 128);
                std::vector<int32_t> prefix(pool.begin(), pool.begin() + hist0);
                if (!prefix.empty()) (void) hist.append_batch(prefix);
                int meta[tqllm_cuda::kPleMetaInts] = {};
                const auto & htoks = hist.tokens();
                meta[0] = int(std::min<size_t>(htoks.size(), size_t(cfg.ngram - 1)));
                for (int i = 0; i < meta[0]; ++i) meta[1 + i] = htoks[htoks.size() - 1 - size_t(i)];
                ck(cudaMemcpy(d_meta, meta, sizeof(meta), cudaMemcpyHostToDevice));

                for (const std::vector<int32_t> & batch : {
                         std::vector<int32_t>{42},
                         std::vector<int32_t>{7, 99, 15, 22},
                         std::vector<int32_t>{1, 2, 99, 99, 5, 6, 7, 8}}) {
                    const auto row_ids = hist.peek_batch(batch);
                    std::vector<float> ref(row_ids.size() * size_t(ple_dim));
                    for (size_t i = 0; i < row_ids.size(); ++i)
                        tqllm::dequantize_host(ple_type, table_host + size_t(row_ids[i]) * row_bytes,
                                               ref.data() + i * size_t(ple_dim), ple_dim);
                    ck(cudaMemcpy(d_toks, batch.data(), batch.size() * sizeof(int), cudaMemcpyHostToDevice));
                    ck(cudaMemset(d_out, 0xA5, (max_elems + kGuardFloats) * sizeof(float)));
                    tqllm_cuda::fn_gather_ple(ple_type, d_table, d_meta, d_toks, d_out, dcfg, int(batch.size()), nullptr);
                    std::vector<float> got(max_elems + kGuardFloats);
                    ck(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    require(cudaGetLastError() == cudaSuccess, "PLE gather CUDA error");
                    require(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0,
                            "PLE device gather mismatch vs peek_batch + dequantize_host for type " + std::to_string(ple_type));
                    const uint8_t * tail_ptr = reinterpret_cast<const uint8_t *>(got.data() + ref.size());
                    const size_t tail_bytes = (got.size() - ref.size()) * sizeof(float);
                    for (size_t tb = 0; tb < tail_bytes; ++tb)
                        require(tail_ptr[tb] == 0xA5u, "PLE device gather overwrote past output end");
                }

                // Tree-mode verify (parents != nullptr) bit-exact against PleTokenHistory::append_tree.
                const std::vector<int32_t> tree_batch = {11, 22, 99, 33, 44, 55, 66, 77};
                PleTokenHistory hist_tree(cfg, 128);
                if (!prefix.empty()) (void) hist_tree.append_batch(prefix);
                const auto tree_ids = hist_tree.append_tree(tree_batch, tree_parents);
                std::vector<float> tref(tree_ids.size() * size_t(ple_dim));
                for (size_t i = 0; i < tree_ids.size(); ++i)
                    tqllm::dequantize_host(ple_type, table_host + size_t(tree_ids[i]) * row_bytes,
                                           tref.data() + i * size_t(ple_dim), ple_dim);
                ck(cudaMemcpy(d_toks, tree_batch.data(), tree_batch.size() * sizeof(int), cudaMemcpyHostToDevice));
                ck(cudaMemcpy(d_parents, tree_parents.data(), tree_parents.size() * sizeof(int), cudaMemcpyHostToDevice));
                ck(cudaMemset(d_out, 0xA5, (max_elems + kGuardFloats) * sizeof(float)));
                tqllm_cuda::fn_gather_ple(ple_type, d_table, d_meta, d_toks, d_out, dcfg, int(tree_batch.size()), nullptr, d_parents);
                std::vector<float> tgot(max_elems + kGuardFloats);
                ck(cudaMemcpy(tgot.data(), d_out, tgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
                require(cudaGetLastError() == cudaSuccess, "PLE tree gather CUDA error");
                require(std::memcmp(tgot.data(), tref.data(), tref.size() * sizeof(float)) == 0,
                        "PLE device tree gather mismatch vs append_tree + dequantize_host for type " + std::to_string(ple_type));
                require(std::memcmp(tgot.data() + max_elems, poison_tail.data(), poison_tail.size()) == 0,
                        "PLE device tree gather overwrote guard tail");
            }

            if (si == 0 && ple_type == tqllm::GGML_Q8_0) {
                auto expect_throw = [](auto && fn, const char * msg) {
                    bool threw = false;
                    try { fn(); } catch (const std::invalid_argument &) { threw = true; }
                    require(threw, msg);
                };
                expect_throw([&] { tqllm_cuda::fn_gather_ple(tqllm::GGML_Q5_K, d_table, d_meta, d_toks, d_out, dcfg, 1, nullptr); },
                             "fn_gather_ple must throw on unsupported dtype");
                expect_throw([&] { tqllm_cuda::fn_gather_ple(tqllm::GGML_Q8_0, d_table + 1, d_meta, d_toks, d_out, dcfg, 1, nullptr); },
                             "fn_gather_ple must throw on misaligned table pointer");
                PleHashDevice bad_ng = dcfg; bad_ng.ngram = 9;
                expect_throw([&] { tqllm_cuda::fn_gather_ple(tqllm::GGML_Q8_0, d_table, d_meta, d_toks, d_out, bad_ng, 1, nullptr); },
                             "fn_gather_ple must throw on ngram > kMaxPleNgram");
                PleHashDevice bad_dim = dcfg; bad_dim.ple_dim = 48;
                expect_throw([&] { tqllm_cuda::fn_gather_ple(tqllm::GGML_Q8_0, d_table, d_meta, d_toks, d_out, bad_dim, 1, nullptr); },
                             "fn_gather_ple must throw on ple_dim % 32 != 0");
            }
            cudaFreeHost(h_raw);
        }
        cudaFree(d_out); cudaFree(d_parents); cudaFree(d_toks); cudaFree(d_meta);
        cudaFree(d_voc); cudaFree(d_off); cudaFree(d_mult);
    }
    require(cudaGetLastError() == cudaSuccess, "PLE parity left sticky CUDA error");
}

void mtp_embed_hnorm_cat_parity() {
    for (uint32_t t : {tqllm::GGML_Q5_K, tqllm::GGML_Q6_K, tqllm::GGML_Q4_K, tqllm::GGML_Q8_0, tqllm::GGML_BF16, tqllm::GGML_F16})
        require(tqllm_cuda::fn_embd_gpu_type_supported(t), "expected embd GPU type supported");
    for (uint32_t t : {uint32_t(tqllm::GGML_F32), uint32_t(tqllm::GGML_Q4_0), uint32_t(tqllm::GGML_IQ4_NL), 999u})
        require(!tqllm_cuda::fn_embd_gpu_type_supported(t), "expected embd GPU type rejected");

    const int hc = 4, vocab = 6;
    const float eps = 1e-6f;
    constexpr size_t kGuard = 256;
    std::mt19937 rng(20260418u);

    const std::vector<std::vector<int>> id_batches = {
        {3},
        {-1},
        {0, 3, 5, 3, -1, vocab},
    };
    const int max_n = 6;

    // Cover both MAX_K=8 (h=512, 2048) and MAX_K=16 (h=4096) unrolled kernel specializations.
    for (int h : {512, 2048, 4096}) {
        std::vector<float> h_rows_h(size_t(max_n) * hc * h), enorm_h(h), hnorm_h(size_t(hc) * h);
        for (size_t i = 0; i < h_rows_h.size(); ++i) h_rows_h[i] = 0.01f * float(int(i % 29) - 14);
        for (int i = 0; i < h; ++i) enorm_h[i] = 0.5f + 0.002f * float(i % 23);
        for (size_t i = 0; i < hnorm_h.size(); ++i) hnorm_h[i] = 0.7f + 0.003f * float(i % 19);

        int * d_ids = nullptr;
        float * d_h = nullptr, * d_ew = nullptr, * d_hw = nullptr;
        float * d_de = nullptr, * d_en = nullptr, * d_hn = nullptr, * d_ref = nullptr, * d_got = nullptr;
        __nv_bfloat16 * d_bf16 = nullptr;
        ck(cudaMalloc(&d_ids, size_t(max_n) * sizeof(int)));
        ck(cudaMalloc(&d_h, h_rows_h.size() * sizeof(float)));
        ck(cudaMalloc(&d_ew, enorm_h.size() * sizeof(float)));
        ck(cudaMalloc(&d_hw, hnorm_h.size() * sizeof(float)));
        ck(cudaMalloc(&d_de, (size_t(max_n) * h + kGuard) * sizeof(float)));
        ck(cudaMalloc(&d_bf16, (size_t(max_n) * h + kGuard) * sizeof(__nv_bfloat16)));
        ck(cudaMalloc(&d_en, size_t(max_n) * h * sizeof(float)));
        ck(cudaMalloc(&d_hn, size_t(max_n) * hc * h * sizeof(float)));
        ck(cudaMalloc(&d_ref, size_t(max_n) * hc * 2 * h * sizeof(float)));
        ck(cudaMalloc(&d_got, (size_t(max_n) * hc * 2 * h + kGuard) * sizeof(float)));
        ck(cudaMemcpy(d_h, h_rows_h.data(), h_rows_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_ew, enorm_h.data(), enorm_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_hw, hnorm_h.data(), hnorm_h.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (uint32_t embd_type : {tqllm::GGML_Q5_K, tqllm::GGML_Q6_K, tqllm::GGML_Q4_K, tqllm::GGML_Q8_0, tqllm::GGML_BF16, tqllm::GGML_F16}) {
            uint64_t blk = 0, bpb = 0;
            require(tqllm::gguf_block_layout(embd_type, blk, bpb), "embd block layout");
            const size_t row_bytes = (size_t(h) / size_t(blk)) * size_t(bpb);
            std::vector<uint8_t> table_h(size_t(vocab) * row_bytes);
            fill_typed_table(embd_type, h, vocab, table_h.data(), rng);
            stamp_edge_cases(embd_type, h, table_h.data());
            stamp_edge_cases(embd_type, h, table_h.data() + size_t(3) * row_bytes);

            uint8_t * d_table = nullptr;
            ck(cudaMalloc(&d_table, table_h.size()));
            ck(cudaMemcpy(d_table, table_h.data(), table_h.size(), cudaMemcpyHostToDevice));

            for (const auto & ids_h : id_batches) {
                const int n = int(ids_h.size());
                ck(cudaMemcpy(d_ids, ids_h.data(), size_t(n) * sizeof(int), cudaMemcpyHostToDevice));
                std::vector<float> host_f32(size_t(n) * h, 0.f);
                std::vector<uint16_t> host_bf16(size_t(n) * h, 0u);
                for (int t = 0; t < n; ++t) {
                    const int id = ids_h[size_t(t)];
                    if (id >= 0 && id < vocab)
                        tqllm::dequantize_host(embd_type, table_h.data() + size_t(id) * row_bytes, host_f32.data() + size_t(t) * h, h);
                    for (int c = 0; c < h; ++c)
                        host_bf16[size_t(t) * h + size_t(c)] = f32_to_bf16_rn_bits(host_f32[size_t(t) * h + size_t(c)]);
                }

                ck(cudaMemset(d_de, 0xA5, (size_t(max_n) * h + kGuard) * sizeof(float)));
                tqllm_cuda::fn_gather_embd_rows_f32(embd_type, d_table, d_ids, d_de, h, n, vocab, nullptr);
                std::vector<float> got_f32(size_t(n) * h + kGuard);
                ck(cudaMemcpy(got_f32.data(), d_de, got_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
                require(cudaGetLastError() == cudaSuccess, "fn_gather_embd_rows_f32 CUDA error");
                require(std::memcmp(got_f32.data(), host_f32.data(), host_f32.size() * sizeof(float)) == 0,
                        "fn_gather_embd_rows_f32 mismatch vs dequantize_host for type " + std::to_string(embd_type));
                const uint8_t * de_guard = reinterpret_cast<const uint8_t *>(got_f32.data() + host_f32.size());
                for (size_t g = 0; g < kGuard * sizeof(float); ++g)
                    require(de_guard[g] == 0xA5u, "fn_gather_embd_rows_f32 overwrote tail guard");

                ck(cudaMemset(d_bf16, 0xA5, (size_t(max_n) * h + kGuard) * sizeof(__nv_bfloat16)));
                tqllm_cuda::fn_gather_embd_rows_bf16(embd_type, d_table, d_ids, d_bf16, h, n, vocab, nullptr);
                std::vector<uint16_t> got_bf16(size_t(n) * h + kGuard);
                ck(cudaMemcpy(got_bf16.data(), d_bf16, got_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                require(cudaGetLastError() == cudaSuccess, "fn_gather_embd_rows_bf16 CUDA error");
                require(std::memcmp(got_bf16.data(), host_bf16.data(), host_bf16.size() * sizeof(uint16_t)) == 0,
                        "fn_gather_embd_rows_bf16 mismatch vs host BF16 round for type " + std::to_string(embd_type));
                const uint8_t * bf_guard = reinterpret_cast<const uint8_t *>(got_bf16.data() + host_bf16.size());
                for (size_t g = 0; g < kGuard * sizeof(uint16_t); ++g)
                    require(bf_guard[g] == 0xA5u, "fn_gather_embd_rows_bf16 overwrote tail guard");

                ck(cudaMemset(d_en, 0xA5, size_t(n) * h * sizeof(float)));
                ck(cudaMemset(d_hn, 0xA5, size_t(n) * hc * h * sizeof(float)));
                ck(cudaMemset(d_ref, 0xA5, size_t(n) * hc * 2 * h * sizeof(float)));
                tqllm_cuda::hc_norm(d_de, d_ew, d_en, h, 1, n, eps, nullptr);
                tqllm_cuda::hc_norm(d_h, d_hw, d_hn, h, hc, n, eps, nullptr);
                for (int t = 0; t < n; ++t) {
                    const float * ep = d_en + size_t(t) * h;
                    const size_t pitch = size_t(2 * h) * sizeof(float), row = size_t(h) * sizeof(float);
                    float * base = d_ref + size_t(t) * hc * 2 * h;
                    for (int s = 0; s < hc; ++s) ck(cudaMemcpy(base + size_t(s) * 2 * h, ep, row, cudaMemcpyDeviceToDevice));
                    ck(cudaMemcpy2D(base + h, pitch, d_hn + size_t(t) * hc * h, row, row, hc, cudaMemcpyDeviceToDevice));
                }

                const size_t cat_elems = size_t(n) * hc * 2 * h;
                ck(cudaMemset(d_got, 0xA5, (size_t(max_n) * hc * 2 * h + kGuard) * sizeof(float)));
                require(tqllm_cuda::fn_mtp_embed_hnorm_cat(embd_type, d_table, d_ids, d_h, d_ew, d_hw, d_got, h, hc, n, vocab, eps, nullptr),
                        "fn_mtp_embed_hnorm_cat returned false for type " + std::to_string(embd_type));
                std::vector<float> ref(cat_elems), got(cat_elems + kGuard);
                ck(cudaMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(got.data(), d_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                require(cudaGetLastError() == cudaSuccess, "fn_mtp_embed_hnorm_cat CUDA error");
                require(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0,
                        "fn_mtp_embed_hnorm_cat mismatch vs separate gather + 2x hc_norm + concat for type " + std::to_string(embd_type));
                const uint8_t * got_guard = reinterpret_cast<const uint8_t *>(got.data() + cat_elems);
                for (size_t g = 0; g < kGuard * sizeof(float); ++g)
                    require(got_guard[g] == 0xA5u, "fn_mtp_embed_hnorm_cat overwrote tail guard");
            }

            if (h == 512 && embd_type == tqllm::GGML_Q5_K) {
                require(!tqllm_cuda::fn_mtp_embed_hnorm_cat(tqllm::GGML_IQ4_NL, d_table, d_ids, d_h, d_ew, d_hw, d_got, h, hc, 1, vocab, eps, nullptr),
                        "fn_mtp_embed_hnorm_cat must reject unsupported dtype");
                require(!tqllm_cuda::fn_mtp_embed_hnorm_cat(embd_type, d_table + 1, d_ids, d_h, d_ew, d_hw, d_got, h, hc, 1, vocab, eps, nullptr),
                        "fn_mtp_embed_hnorm_cat must reject odd table pointer");
                require(!tqllm_cuda::fn_mtp_embed_hnorm_cat(embd_type, d_table, d_ids, d_h, d_ew, d_hw, d_got, 4352, hc, 1, vocab, eps, nullptr),
                        "fn_mtp_embed_hnorm_cat must reject h > 4096");
                require(!tqllm_cuda::fn_mtp_embed_hnorm_cat(embd_type, d_table, d_ids, d_h, d_ew, d_hw, d_got, 300, hc, 1, vocab, eps, nullptr),
                        "fn_mtp_embed_hnorm_cat must reject h % 256 != 0");
                require(!tqllm_cuda::fn_mtp_embed_hnorm_cat(embd_type, d_table, d_ids, d_h, d_ew, d_hw, d_got, h, hc, 1, vocab, 0.f, nullptr),
                        "fn_mtp_embed_hnorm_cat must reject eps <= 0");
                require(!tqllm_cuda::fn_mtp_embed_hnorm_cat(embd_type, d_table, d_ids, d_h, d_ew, d_hw, d_got, h, hc, 1, vocab, std::numeric_limits<float>::quiet_NaN(), nullptr),
                        "fn_mtp_embed_hnorm_cat must reject NaN eps");
                auto expect_throw = [](auto && fn, const char * msg) {
                    bool threw = false;
                    try { fn(); } catch (const std::invalid_argument &) { threw = true; }
                    require(threw, msg);
                };
                expect_throw([&] { tqllm_cuda::fn_gather_embd_rows_f32(tqllm::GGML_IQ4_NL, d_table, d_ids, d_de, h, 1, vocab, nullptr); },
                             "fn_gather_embd_rows_f32 must throw on unsupported dtype");
                expect_throw([&] { tqllm_cuda::fn_gather_embd_rows_bf16(tqllm::GGML_IQ4_NL, d_table, d_ids, d_bf16, h, 1, vocab, nullptr); },
                             "fn_gather_embd_rows_bf16 must throw on unsupported dtype");
                expect_throw([&] { tqllm_cuda::fn_gather_embd_rows_f32(embd_type, d_table + 1, d_ids, d_de, h, 1, vocab, nullptr); },
                             "fn_gather_embd_rows_f32 must throw on odd table pointer");
                expect_throw([&] { tqllm_cuda::fn_gather_embd_rows_bf16(embd_type, d_table + 1, d_ids, d_bf16, h, 1, vocab, nullptr); },
                             "fn_gather_embd_rows_bf16 must throw on odd table pointer");
            }
            cudaFree(d_table);
        }

        cudaFree(d_got); cudaFree(d_ref); cudaFree(d_hn); cudaFree(d_en); cudaFree(d_bf16); cudaFree(d_de);
        cudaFree(d_hw); cudaFree(d_ew); cudaFree(d_h); cudaFree(d_ids);
    }
    require(cudaGetLastError() == cudaSuccess, "MTP embed parity left sticky CUDA error");
}

void write_gpu_tables_fixture(const std::string & path, uint32_t embd_type, uint32_t ple_type, bool bad_ple_bounds) {
    constexpr uint32_t H = 256, PLE_DIM = 64, NGRAM = 3, HPN = 2, VOC = 16, PLE_ROWS = 40;
    const std::pair<const char *, uint32_t> u32_kv[] = {
        {"block_count", 1}, {"embedding_length", H}, {"expert_count", 2}, {"expert_used_count", 1},
        {"expert_feed_forward_length", 32}, {"expert_shared_feed_forward_length", 32},
        {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 16},
        {"ssm.group_count", 1}, {"ssm.time_step_rank", 1}, {"ssm.state_size", 32}, {"ssm.conv_kernel", 4},
        {"attention.head_count", 2}, {"attention.head_count_kv", 1}, {"attention.key_length", 32},
        {"rope.dimension_count", 32}, {"rope.freq_base", 10000}, {"ssm.inner_size", 2},
        {"embedding_length_per_layer_input", PLE_DIM}, {"ple.conv_kernel", 4}, {"ple.ngram_size", NGRAM},
        {"ple.heads_per_ngram", HPN}, {"ple.eos_token_id", 99}, {"ple.image_token_id", 0},
    };
    std::mt19937 rng(20260419u);
    auto make_typed = [&](uint32_t ty, int cols, int rows) {
        uint64_t blk = 0, bpb = 0;
        if (ty == tqllm::GGML_F32) { blk = 1; bpb = 4; }
        else require(tqllm::gguf_block_layout(ty, blk, bpb), "fixture block layout");
        std::vector<uint8_t> raw((size_t(cols) / size_t(blk)) * size_t(bpb) * size_t(rows));
        if (ty == tqllm::GGML_F32) {
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t(rng() & 0xFFu);
        } else {
            fill_typed_table(ty, cols, rows, raw.data(), rng);
            stamp_edge_cases(ty, cols, raw.data());
        }
        return raw;
    };
    const auto embd_raw = make_typed(embd_type, int(H), int(VOC));
    const auto ple_raw = make_typed(ple_type, int(PLE_DIM), int(PLE_ROWS));
    const std::vector<uint8_t> extra_raw(16384u, 0x3Fu);  // separate pages for discard_source_pages() check

    std::vector<char> hdr = {'G', 'G', 'U', 'F'};
    put<uint32_t>(hdr, 3);
    put<uint64_t>(hdr, 3);  // token_embd, per_layer_token_embd, blk.0.extra
    put<uint64_t>(hdr, std::size(u32_kv) + 6);
    text(hdr, "general.architecture"); put<uint32_t>(hdr, 8); text(hdr, "qwen4exp");
    for (const auto & [k, v] : u32_kv) { text(hdr, std::string("qwen4exp.") + k); put<uint32_t>(hdr, 4); put<uint32_t>(hdr, v); }
    text(hdr, "qwen4exp.attention.layer_norm_rms_epsilon"); put<uint32_t>(hdr, 6); put<float>(hdr, 1e-6f);
    auto put_u32_arr = [&](const std::string & k, std::initializer_list<uint32_t> vals) {
        text(hdr, k); put<uint32_t>(hdr, 9); put<uint32_t>(hdr, 4); put<uint64_t>(hdr, vals.size());
        for (uint32_t v : vals) put<uint32_t>(hdr, v);
    };
    put_u32_arr("qwen4exp.ple.layers", {0});
    put_u32_arr("qwen4exp.ple.layer_multipliers", {13, 29, 47});
    put_u32_arr("qwen4exp.ple.head_offsets", {0, 8, 17, 29});
    put_u32_arr("qwen4exp.ple.head_vocab_sizes", bad_ple_bounds ? std::initializer_list<uint32_t>{8, 9, 12, 12}
                                                                : std::initializer_list<uint32_t>{8, 9, 12, 11});

    uint64_t off = 0;
    auto add_t = [&](const std::string & name, uint32_t ty, uint64_t c0, uint64_t c1, size_t bytes) {
        text(hdr, name); put<uint32_t>(hdr, 2); put<uint64_t>(hdr, c0); put<uint64_t>(hdr, c1);
        put<uint32_t>(hdr, ty); put<uint64_t>(hdr, off);
        off += (uint64_t(bytes) + 31u) & ~uint64_t(31u);
    };
    add_t("token_embd.weight", embd_type, H, VOC, embd_raw.size());
    add_t("blk.0.extra.weight", tqllm::GGML_BF16, 64, extra_raw.size() / 128, extra_raw.size());
    add_t("per_layer_token_embd.weight", ple_type, PLE_DIM, PLE_ROWS, ple_raw.size());
    hdr.resize((hdr.size() + 31) / 32 * 32);
    auto append_padded = [&](const std::vector<uint8_t> & d) {
        hdr.insert(hdr.end(), reinterpret_cast<const char *>(d.data()), reinterpret_cast<const char *>(d.data() + d.size()));
        hdr.resize((hdr.size() + 31) / 32 * 32);
    };
    append_padded(embd_raw);
    append_padded(extra_raw);
    append_padded(ple_raw);
    std::ofstream out(path, std::ios::binary);
    require(bool(out.write(hdr.data(), std::streamsize(hdr.size()))), "could not write gpu tables GGUF fixture");
}

// Anonymous memory (kB) in this process's mappings of `path`: page copies, not the file's own pages.
long anonymous_kb_of(const std::string & path) {
    std::ifstream f("/proc/self/smaps");
    long kb = 0;
    bool in = false;
    for (std::string l; std::getline(f, l);) {
        if (l.find('-') != std::string::npos && l.find(':') > l.find('-')) in = l.size() >= path.size() && l.compare(l.size() - path.size(), path.size(), path) == 0;
        else if (in && l.rfind("Anonymous:", 0) == 0) kb += std::stol(l.substr(10));
    }
    return kb;
}

void gpu_embd_ple_prepare_test() {
    // 1) The RAM rule itself: tests/memory_plan.cpp (optional_pin_fits).
    require(tqllm::cgroup_available("68719476736\n", "anon 1073741824\nunevictable 1073741824\n") ==
            (size_t(64) << 30) - (size_t(1) << 30), "cgroup_available does not double-count unevictable mlock'd anon");

    const auto prefix = std::filesystem::temp_directory_path() / ("tqllm-gpu-tables-" + std::to_string(getpid()));
    const std::string good_path = prefix.string() + "-good.gguf";
    const std::string bad_path = prefix.string() + "-bad.gguf";
    struct Cleanup {
        const std::string & a, & b;
        ~Cleanup() { unsetenv("TQFN_GPU_PLE"); std::filesystem::remove(a); std::filesystem::remove(b); }
    } cleanup{good_path, bad_path};
    write_gpu_tables_fixture(good_path, tqllm::GGML_Q6_K, tqllm::GGML_Q8_0, false);
    write_gpu_tables_fixture(bad_path, tqllm::GGML_F32, tqllm::GGML_Q8_0, true);

    char prog[] = "test-gpu-embd-ple-prepare", unused[] = "-";
    const size_t reg_before = tqllm::registered_file_bytes().load();
    {
        std::string p = good_path;
        char * args[] = {prog, unused, p.data()};
        Checkpoint cp(std::size(args), args);
        cp.resident = true;

        // Before warm_tensor(), prepare_gpu_ple() must not activate.
        cp.prepare_gpu_ple();
        require(!cp.gpu_ple(), "prepare_gpu_ple must require warmed tensor");

        // warm_tensor() -> is_warmed() true; release_tensor() -> is_warmed() cleared.
        const auto & ple_f = cp.file("per_layer_token_embd.weight");
        require(ple_f.warm_tensor("per_layer_token_embd.weight", 2) > 0 && ple_f.is_warmed("per_layer_token_embd.weight"),
                "warm_tensor marks PLE warmed");
        ple_f.release_tensor("per_layer_token_embd.weight");
        require(!ple_f.is_warmed("per_layer_token_embd.weight"), "release_tensor clears warmed_ state");
        require(ple_f.warm_tensor("per_layer_token_embd.weight", 2) > 0 && ple_f.is_warmed("per_layer_token_embd.weight"),
                "re-warming PLE restores warmed_ state");

        // TQFN_GPU_PLE=0 opt-out works; empty string does not disable.
        setenv("TQFN_GPU_PLE", "0", 1);
        cp.prepare_gpu_ple();
        require(!cp.gpu_ple(), "TQFN_GPU_PLE=0 must disable GPU PLE mapping");
        unsetenv("TQFN_GPU_PLE");
        cp.prepare_gpu_ple(tqllm::host_ram_bytes());
        require(!cp.gpu_ple(), "no pin when requests need the RAM");
        setenv("TQFN_GPU_PLE", "", 1);
        cp.prepare_gpu_ple();
        require(cp.gpu_ple() != nullptr && cp.gpu_ple_type() == tqllm::GGML_Q8_0,
                "empty TQFN_GPU_PLE must not disable GPU PLE mapping");
        if (cp.gpu_ple_registered_bytes() > 0) {
            require(tqllm::registered_file_bytes().load() == reg_before + cp.gpu_ple_registered_bytes(),
                    "prepare_gpu_ple must account registered file bytes in registered_file_bytes()");
            require(anonymous_kb_of(good_path) == 0, "pinning the table must not copy its pages (a private mapping's are)");
        }
        unsetenv("TQFN_GPU_PLE");

        // prepare_gpu_embd() loads Q6_K table to VRAM, release_gpu_embd() frees it cleanly, and reload gathers bit-identically.
        cp.prepare_gpu_embd();
        require(cp.gpu_embd() != nullptr && cp.gpu_embd_bytes() > 0 &&
                cp.gpu_embd_type() == tqllm::GGML_Q6_K && cp.gpu_embd_vocab() == 16,
                "prepare_gpu_embd must activate for Q6_K");
        const size_t rel_embd = cp.release_gpu_embd();
        require(rel_embd > 0 && cp.gpu_embd() == nullptr && cp.gpu_embd_bytes() == 0 &&
                cp.gpu_embd_type() == 0 && cp.gpu_embd_vocab() == 0 && cp.release_gpu_embd() == 0,
                "release_gpu_embd must free table and reset metadata idempotently");
        cp.prepare_gpu_embd();
        require(cp.gpu_embd() != nullptr && cp.gpu_embd_bytes() == rel_embd &&
                cp.gpu_embd_type() == tqllm::GGML_Q6_K && cp.gpu_embd_vocab() == 16,
                "prepare_gpu_embd must reload after release_gpu_embd");
        const std::vector<int> tids = {0, 5, 15, 2};
        const std::vector<uint64_t> rows(tids.begin(), tids.end());
        const auto ref_embd = cp.file("token_embd.weight").gather_rows("token_embd.weight", rows);
        int * d_toks = nullptr;
        float * d_out = nullptr;
        ck(cudaMalloc(&d_toks, tids.size() * sizeof(int)));
        ck(cudaMalloc(&d_out, ref_embd.size() * sizeof(float)));
        ck(cudaMemcpy(d_toks, tids.data(), tids.size() * sizeof(int), cudaMemcpyHostToDevice));
        tqllm_cuda::fn_gather_embd_rows_f32(cp.gpu_embd_type(), cp.gpu_embd(), d_toks, d_out, 256, int(tids.size()), cp.gpu_embd_vocab(), nullptr);
        std::vector<float> got_embd(ref_embd.size());
        ck(cudaMemcpy(got_embd.data(), d_out, got_embd.size() * sizeof(float), cudaMemcpyDeviceToHost));
        require(std::memcmp(got_embd.data(), ref_embd.data(), ref_embd.size() * sizeof(float)) == 0,
                "Checkpoint prepare_gpu_embd Q6_K gather must match host gather_rows bitwise");

        // discard_source_pages() keeps pinned PLE intact and subsequent GPU PLE gather stays bit-identical to host.
        require(cp.discard_source_pages(), "discard_source_pages must succeed with pinned PLE shard");
        tqllm::PleTokenHistory hist(cp.config.ple, 64);
        const auto ple_ids = hist.peek_batch(tids);
        const std::vector<uint64_t> ple_rows(ple_ids.begin(), ple_ids.end());
        const auto ref_ple = ple_f.gather_rows("per_layer_token_embd.weight", ple_rows);
        int * d_meta = nullptr;
        int meta[tqllm_cuda::kPleMetaInts] = {};
        ck(cudaMalloc(&d_meta, sizeof(meta)));
        ck(cudaMemcpy(d_meta, meta, sizeof(meta), cudaMemcpyHostToDevice));
        ck(cudaMemset(d_out, 0xA5, ref_ple.size() * sizeof(float)));
        tqllm_cuda::fn_gather_ple(cp.gpu_ple_type(), cp.gpu_ple(), d_meta, d_toks, d_out, cp.gpu_ple_hash(), int(tids.size()), nullptr);
        std::vector<float> got_ple(ref_ple.size());
        ck(cudaMemcpy(got_ple.data(), d_out, got_ple.size() * sizeof(float), cudaMemcpyDeviceToHost));
        require(std::memcmp(got_ple.data(), ref_ple.data(), ref_ple.size() * sizeof(float)) == 0,
                "Checkpoint prepare_gpu_ple Q8_0 gather after discard_source_pages must match host gather_rows bitwise");
        cudaFree(d_meta); cudaFree(d_out); cudaFree(d_toks);
    }
    require(tqllm::registered_file_bytes().load() == reg_before,
            "~Checkpoint must restore registered_file_bytes() after cudaHostUnregister");
    require(cudaGetLastError() == cudaSuccess, "~Checkpoint teardown left sticky CUDA error");

    // 2) Unsupported embd dtype (F32) and out-of-bounds PLE head (offset + vocab_size > ne[1]) must decline safely.
    {
        std::string p = bad_path;
        char * args[] = {prog, unused, p.data()};
        Checkpoint cp(std::size(args), args);
        cp.resident = true;
        require(cp.file("per_layer_token_embd.weight").warm_tensor("per_layer_token_embd.weight", 2) > 0, "warm bad fixture");
        cp.prepare_gpu_embd();
        cp.prepare_gpu_ple();
        require(!cp.gpu_embd(), "prepare_gpu_embd must decline unsupported F32 dtype");
        require(!cp.gpu_ple(), "prepare_gpu_ple must decline out-of-bounds PLE head offsets+vocab_sizes");
    }
    require(cudaGetLastError() == cudaSuccess, "bad-fixture teardown left sticky CUDA error");
}

void fp8_plan_lifecycle_test() {
    std::string path = (std::filesystem::temp_directory_path() / ("tqllm-fp8-life-" + std::to_string(getpid()) + ".gguf")).string();
    struct Cleanup { const std::string & path; ~Cleanup() { std::filesystem::remove(path); } } cleanup{path};
    write_fixture(path, false);
    char program[] = "test-fp8-life", unused[] = "-";
    char * args[] = {program, unused, path.data()};
    Checkpoint cp(std::size(args), args);
    int fails = 0;
    auto check = [&](bool ok, const char * msg) {
        std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", msg);
        if (!ok) ++fails;
    };
    cp.rt.fp8_allow_alloc = true;
    cp.rt.fp8_planned = true;
    cp.rt.fp8_plan = tqllm::flashnext::Fp8PrefillPlan{};
    cp.rt.fp8_plan.mode = tqllm::flashnext::Fp8PrefillMode::Full;
    cp.rt.fp8_plan.max_w = 2 * tqllm::flashnext::kMiB;
    cp.rt.fp8_plan.init_x = 2 * tqllm::flashnext::kMiB;
    cp.rt.fp8_plan.max_rows = 256;
    cp.rt.fp8_plan.max_tok = 256;
    cp.rt.fp8_plan.ws_bytes = tqllm_cuda::Fp8Gemm::kDefaultWsBytes;
    check(!cp.sync_fp8_to_plan() && !cp.evict_fp8_res_to_plan() && !cp.shrink_fp8_to_plan(),
          "sync/evict/shrink_fp8_to_plan return false when !fp8_");
    if (tqllm_cuda::Fp8Gemm::supported()) {
        check(cp.ensure_fp8() && cp.fp8_ != nullptr, "ensure_fp8 initializes Full fp8_");
        check(cp.ensure_head_fp8(256, 64, 16) && cp.head_fp8_ != nullptr, "ensure_head_fp8 initializes head_fp8_");
        (void) cp.ensure_fp8_tmp(4096);
        check(cp.fp8_tmp_ != nullptr && cp.fp8_resident_bytes() == 0, "fp8_tmp_ allocated and fp8_ resident_used == 0");
        const size_t freed_hi = cp.release_fp8_if_needed(false);
        check(freed_hi > 0 && !cp.fp8_ && !cp.fp8_tmp_ && cp.head_fp8_ != nullptr,
              "release_fp8_if_needed drops fp8_+fp8_tmp_ while keeping head_fp8_ when free >= keep_b");
        cp.run.tune.reserve_set = true;
        cp.run.tune.reserve_mb = 1 << 24;  // 16 TiB: more than any machine has free (a 128 GB GB10 had more than 100,000 MiB)
        const size_t freed_lo = cp.release_fp8_if_needed(false);
        check(freed_lo > 0 && !cp.head_fp8_,
              "release_fp8_if_needed drops head_fp8_ when free < keep_b");
        cp.run.tune.reserve_set = false;
        cp.run.tune.reserve_mb = 0;
        check(cp.ensure_head_fp8(256, 64, 16) && cp.head_fp8_ != nullptr, "re-create head_fp8_ for release_fp8_all check");
        check(cp.release_fp8_all() > 0 && !cp.head_fp8_, "release_fp8_all still drops head_fp8_ for low-VRAM / make_room");

        // Full -> Compact split lifecycle: evict_fp8_res_to_plan() evicts ONLY res_ before borrow_banks(),
        // leaving Full scratch intact until post-borrow shrink_fp8_to_plan() shrinks Full -> Compact.
        cp.rt.fp8_plan.mode = tqllm::flashnext::Fp8PrefillMode::Full;
        cp.rt.fp8_plan.res_budget = 4 * tqllm::flashnext::kMiB;
        check(cp.ensure_fp8() && cp.fp8_ != nullptr, "re-create Full fp8_ with res_budget");
        const int R = 256, K = 256, T = 64;
        Device<__half> dw(size_t(R) * K), dx(size_t(T) * K), dy(size_t(T) * R);
        Device<float> sw(R);
        ck(cudaMemset(dw.p, 0, size_t(R) * K * sizeof(__half)));
        ck(cudaMemset(dx.p, 0, size_t(T) * K * sizeof(__half)));
        cp.fp8_->quant_x(dx.p, K, T, K, nullptr);
        cp.fp8_->gemm(dw.p, dw.p, R, K, T, dy.p, R, sw.p, nullptr);
        ck(cudaDeviceSynchronize());
        const size_t full_scr = cp.fp8_prefill_device_bytes();
        check(cp.fp8_resident_bytes() > 0 && full_scr > 0, "Full fp8_ caches resident weight beside scratch");
        cp.rt.fp8_plan.mode = tqllm::flashnext::Fp8PrefillMode::Compact;
        cp.rt.fp8_plan.max_w = tqllm::flashnext::kMiB;
        cp.rt.fp8_plan.init_x = tqllm::flashnext::kMiB;
        cp.rt.fp8_plan.ws_bytes = tqllm_cuda::Fp8Gemm::kCompactWsBytes;
        cp.rt.fp8_plan.res_budget = 0;
        const int ep0 = cp.rt.kv_epoch;
        check(cp.evict_fp8_res_to_plan() && cp.fp8_resident_bytes() == 0 &&
              cp.fp8_prefill_device_bytes() == full_scr && cp.rt.kv_epoch == ep0 + 1,
              "evict_fp8_res_to_plan frees only res_ and leaves Full scratch intact for borrow_banks");
        check(!cp.evict_fp8_res_to_plan(), "evict_fp8_res_to_plan returns false when res_ already within budget");
        check(cp.shrink_fp8_to_plan() && cp.fp8_prefill_device_bytes() < full_scr && cp.rt.kv_epoch == ep0 + 2,
              "shrink_fp8_to_plan shrinks Full -> Compact scratch after borrow_banks");
        check(!cp.shrink_fp8_to_plan(), "shrink_fp8_to_plan returns false once already Compact");
        (void) cp.release_fp8_all();
    }
    require(fails == 0, "fp8_plan_lifecycle_test had failures");
}
}

int main(int argc, char ** argv) try {
    if (argc == 1) {
        rejects_incompatible_mtp_before_conversion();
        std::puts("PASS rejects_incompatible_mtp_before_conversion");
        counts_only_mtp_layer_bytes();
        std::puts("PASS counts_only_mtp_layer_bytes");
        mtp_pair_replaces_stacked_rows();
        std::puts("PASS mtp_pair_replaces_stacked_rows");
        fp8_plan_lifecycle_test();
        std::puts("PASS fp8_plan_lifecycle_test");
    } else {
        require(argc == 2, "expected one test case name");
        const std::string test = argv[1];
        if (test == "ple_device_gather") {
            ple_device_gather_parity();
            std::printf("PASS %s\n", argv[1]);
            return 0;
        }
        if (test == "mtp_embed_hnorm_cat") {
            mtp_embed_hnorm_cat_parity();
            std::printf("PASS %s\n", argv[1]);
            return 0;
        }
        if (test == "gpu_embd_ple_prepare") {
            gpu_embd_ple_prepare_test();
            std::printf("PASS %s\n", argv[1]);
            return 0;
        }
        if (test == "bf16_pair") tqllm::skip_test_without_mma("BF16 U4H pair dispatch");
        std::string path = (std::filesystem::temp_directory_path() / ("tqllm-bf16-" + std::to_string(getpid()) + ".gguf")).string();
        struct Cleanup { const std::string & path; ~Cleanup() { std::filesystem::remove(path); } } cleanup{path};
        write_fixture(path, false);
        char program[] = "test-bf16-residency", unused[] = "-";
        char * args[] = {program, unused, path.data()};
        Checkpoint cp(std::size(args), args);
        cp.resident = true;
        require(cp.mixer_in_file("blk.0.hc_attn_"), "the file stores the merged mixer rows");
        if (test == "bf16_pair") rejects_bf16_pair_without_upload(cp);
        else if (test == "bf16_residency") shares_resident_bf16_rows(cp);
        else if (test == "bf16_requantized_parent") keeps_bf16_rows_of_requantized_parent(cp);
        else throw std::runtime_error("unknown test case: " + test);
        std::printf("PASS %s\n", argv[1]);
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FAIL %s: %s\n", argc > 1 ? argv[1] : "rejects_incompatible_mtp_before_conversion", e.what());
    return 1;
}
