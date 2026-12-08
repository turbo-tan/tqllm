#include "fn_checkpoint.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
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

void ple_device_gather_parity() {
    using tqllm::PleHashConfig;
    using tqllm::PleTokenHistory;
    using tqllm_cuda::PleHashDevice;
    const PleHashConfig cfg{
        3, 2, 99, 0,
        {13ULL, 29ULL, 47ULL},
        {0ULL, 8ULL, 17ULL, 29ULL},
        {8ULL, 9ULL, 12ULL, 11ULL}
    };
    const int ple_dim = 64, nb = ple_dim / 32, row_bytes = nb * 18, total_rows = 40;
    const int num_heads = (cfg.ngram - 1) * cfg.heads_per_ngram;
    void * h_raw = nullptr;
    ck(cudaHostAlloc(&h_raw, total_rows * row_bytes, cudaHostAllocMapped));
    auto * table_host = static_cast<uint8_t *>(h_raw);
    for (int r = 0; r < total_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = table_host + size_t(r) * row_bytes + size_t(b) * 18;
            const uint16_t d = uint16_t(0x3400 + ((r * 7 + b * 13) & 0x3FF));
            blk[0] = uint8_t(d & 0xff);
            blk[1] = uint8_t((d >> 8) & 0xff);
            for (int j = 0; j < 16; ++j) blk[2 + j] = uint8_t(((r * 17 + b * 31 + j * 11) * 29) & 0xff);
        }
    }
    uint8_t * d_table = nullptr;
    ck(cudaHostGetDevicePointer(&d_table, h_raw, 0));

    uint64_t * d_mult = nullptr, * d_off = nullptr, * d_voc = nullptr;
    ck(cudaMalloc(&d_mult, cfg.multipliers.size() * sizeof(uint64_t)));
    ck(cudaMalloc(&d_off, cfg.offsets.size() * sizeof(uint64_t)));
    ck(cudaMalloc(&d_voc, cfg.vocab_sizes.size() * sizeof(uint64_t)));
    ck(cudaMemcpy(d_mult, cfg.multipliers.data(), cfg.multipliers.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_off, cfg.offsets.data(), cfg.offsets.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_voc, cfg.vocab_sizes.data(), cfg.vocab_sizes.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    const PleHashDevice dcfg{cfg.ngram, cfg.heads_per_ngram, cfg.eos, ple_dim, d_mult, d_off, d_voc};

    int * d_meta = nullptr, * d_toks = nullptr;
    float * d_out = nullptr;
    const int max_n = 8;
    ck(cudaMalloc(&d_meta, tqllm_cuda::kPleMetaInts * sizeof(int)));
    ck(cudaMalloc(&d_toks, max_n * sizeof(int)));
    ck(cudaMalloc(&d_out, size_t(max_n) * num_heads * ple_dim * sizeof(float)));

    std::vector<int32_t> pool(60);
    for (int i = 0; i < int(pool.size()); ++i) pool[i] = (i % 7 == 3) ? cfg.eos : (10 + i * 3);
    for (int hist0 : {0, 1, 2, 50}) {
        PleTokenHistory hist(cfg, 128);
        std::vector<int32_t> prefix(pool.begin(), pool.begin() + hist0);
        if (!prefix.empty()) (void) hist.append_batch(prefix);
        for (const std::vector<int32_t> & batch : {
                 std::vector<int32_t>{42},
                 std::vector<int32_t>{7, 99, 15, 22},
                 std::vector<int32_t>{1, 2, 99, 99, 5, 6, 7, 8}}) {
            const auto row_ids = hist.peek_batch(batch);
            std::vector<float> ref(row_ids.size() * ple_dim);
            for (size_t i = 0; i < row_ids.size(); ++i)
                tqllm::dequantize_host(20, table_host + size_t(row_ids[i]) * row_bytes, ref.data() + i * ple_dim, ple_dim);

            int meta[tqllm_cuda::kPleMetaInts] = {};
            const auto & htoks = hist.tokens();
            meta[0] = int(std::min<size_t>(htoks.size(), size_t(cfg.ngram - 1)));
            for (int i = 0; i < meta[0]; ++i) meta[1 + i] = htoks[htoks.size() - 1 - size_t(i)];
            ck(cudaMemcpy(d_meta, meta, sizeof(meta), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(d_toks, batch.data(), batch.size() * sizeof(int), cudaMemcpyHostToDevice));
            tqllm_cuda::fn_gather_ple_iq4nl(d_table, d_meta, d_toks, d_out, dcfg, int(batch.size()), nullptr);
            std::vector<float> got(ref.size());
            ck(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            require(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0,
                    "PLE device gather mismatch vs peek_batch + dequantize_host");
        }
    }
    cudaFree(d_out); cudaFree(d_toks); cudaFree(d_meta);
    cudaFree(d_voc); cudaFree(d_off); cudaFree(d_mult);
    cudaFreeHost(h_raw);
}

void mtp_embed_hnorm_cat_parity() {
    const int h = 512, hc = 4, n = 3, vocab = 6;
    const float eps = 1e-6f;
    const size_t row_bytes = size_t(h / 256) * 176;
    std::vector<uint8_t> table_h(size_t(vocab) * row_bytes);
    for (size_t i = 0; i < table_h.size(); ++i) table_h[i] = uint8_t((i * 73 + 19) & 0xff);
    for (int r = 0; r < vocab; ++r) {
        for (int b = 0; b < h / 256; ++b) {
            uint8_t * blk = table_h.data() + size_t(r) * row_bytes + size_t(b) * 176;
            const uint16_t d = 0x3800 + uint16_t(r * 17 + b), dm = 0x3400 + uint16_t(r * 11 + b);
            blk[0] = uint8_t(d & 0xff); blk[1] = uint8_t(d >> 8);
            blk[2] = uint8_t(dm & 0xff); blk[3] = uint8_t(dm >> 8);
        }
    }
    std::vector<int> ids_h = {0, 3, 5};
    std::vector<float> h_rows_h(size_t(n) * hc * h), enorm_h(h), hnorm_h(size_t(hc) * h);
    for (size_t i = 0; i < h_rows_h.size(); ++i) h_rows_h[i] = 0.01f * float(int(i % 29) - 14);
    for (int i = 0; i < h; ++i) enorm_h[i] = 0.5f + 0.002f * float(i % 23);
    for (size_t i = 0; i < hnorm_h.size(); ++i) hnorm_h[i] = 0.7f + 0.003f * float(i % 19);

    uint8_t * d_table = nullptr;
    int * d_ids = nullptr;
    float * d_h = nullptr, * d_ew = nullptr, * d_hw = nullptr;
    float * d_de = nullptr, * d_en = nullptr, * d_hn = nullptr, * d_ref = nullptr, * d_got = nullptr;
    ck(cudaMalloc(&d_table, table_h.size()));
    ck(cudaMalloc(&d_ids, n * sizeof(int)));
    ck(cudaMalloc(&d_h, h_rows_h.size() * sizeof(float)));
    ck(cudaMalloc(&d_ew, enorm_h.size() * sizeof(float)));
    ck(cudaMalloc(&d_hw, hnorm_h.size() * sizeof(float)));
    ck(cudaMalloc(&d_de, size_t(n) * h * sizeof(float)));
    ck(cudaMalloc(&d_en, size_t(n) * h * sizeof(float)));
    ck(cudaMalloc(&d_hn, size_t(n) * hc * h * sizeof(float)));
    ck(cudaMalloc(&d_ref, size_t(n) * hc * 2 * h * sizeof(float)));
    ck(cudaMalloc(&d_got, size_t(n) * hc * 2 * h * sizeof(float)));
    ck(cudaMemcpy(d_table, table_h.data(), table_h.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_ids, ids_h.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_h, h_rows_h.data(), h_rows_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_ew, enorm_h.data(), enorm_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_hw, hnorm_h.data(), hnorm_h.size() * sizeof(float), cudaMemcpyHostToDevice));

    tqllm_cuda::fn_gather_q5k_rows_f32(d_table, d_ids, d_de, h, n, vocab, nullptr);
    tqllm_cuda::hc_norm(d_de, d_ew, d_en, h, 1, n, eps, nullptr);
    tqllm_cuda::hc_norm(d_h, d_hw, d_hn, h, hc, n, eps, nullptr);
    for (int t = 0; t < n; ++t) {
        const float * ep = d_en + size_t(t) * h;
        const size_t pitch = size_t(2 * h) * sizeof(float), row = size_t(h) * sizeof(float);
        float * base = d_ref + size_t(t) * hc * 2 * h;
        for (int s = 0; s < hc; ++s) ck(cudaMemcpy(base + size_t(s) * 2 * h, ep, row, cudaMemcpyDeviceToDevice));
        ck(cudaMemcpy2D(base + h, pitch, d_hn + size_t(t) * hc * h, row, row, hc, cudaMemcpyDeviceToDevice));
    }

    require(tqllm_cuda::fn_mtp_embed_hnorm_cat(d_table, d_ids, d_h, d_ew, d_hw, d_got, h, hc, n, vocab, eps, nullptr),
            "fn_mtp_embed_hnorm_cat returned false");
    std::vector<float> ref(size_t(n) * hc * 2 * h), got(ref.size());
    ck(cudaMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(got.data(), d_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    require(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0,
            "fn_mtp_embed_hnorm_cat mismatch vs separate gather + 2x hc_norm + concat");

    cudaFree(d_got); cudaFree(d_ref); cudaFree(d_hn); cudaFree(d_en); cudaFree(d_de);
    cudaFree(d_hw); cudaFree(d_ew); cudaFree(d_h); cudaFree(d_ids); cudaFree(d_table);
}
}

int main(int argc, char ** argv) try {
    if (argc == 1) {
        rejects_incompatible_mtp_before_conversion();
        std::puts("PASS rejects_incompatible_mtp_before_conversion");
        counts_only_mtp_layer_bytes();
        std::puts("PASS counts_only_mtp_layer_bytes");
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
        if (test == "bf16_pair") tqllm::skip_test_without_mma("BF16 U4H pair dispatch");
        std::string path = (std::filesystem::temp_directory_path() / ("tqllm-bf16-" + std::to_string(getpid()) + ".gguf")).string();
        struct Cleanup { const std::string & path; ~Cleanup() { std::filesystem::remove(path); } } cleanup{path};
        write_fixture(path, false);
        char program[] = "test-bf16-residency", unused[] = "-";
        char * args[] = {program, unused, path.data()};
        Checkpoint cp(std::size(args), args);
        cp.resident = true;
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
