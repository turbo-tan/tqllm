// DeepSeek-V4.1-Flash-1214 metadata & tensor schema unit tests.
#include "deepseek41_arch.hpp"
#include "gguf.hpp"
#include "platform/os_file.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string & msg) {
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        ++failures;
    }
}

struct MiniGgufWriter {
    std::string kv_buf;
    std::string tensor_buf;
    uint64_t n_kv = 0;
    uint64_t n_tensors = 0;
    uint64_t next_off = 0;

    template <class T>
    static void put(std::string & s, T v) {
        s.append(reinterpret_cast<const char *>(&v), sizeof(v));
    }
    static void put_str(std::string & s, const std::string & x) {
        put<uint64_t>(s, x.size());
        s += x;
    }
    void kv_str(const std::string & k, const std::string & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 8);
        put_str(kv_buf, v);
        ++n_kv;
    }
    void kv_u32(const std::string & k, uint32_t v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 4);
        put<uint32_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_i32(const std::string & k, int32_t v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 5);
        put<int32_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_f32(const std::string & k, float v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 6);
        put<float>(kv_buf, v);
        ++n_kv;
    }
    void kv_bool(const std::string & k, bool v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 7);
        put<uint8_t>(kv_buf, v ? 1 : 0);
        ++n_kv;
    }
    void kv_u32s(const std::string & k, const std::vector<uint32_t> & vs) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9);
        put<uint32_t>(kv_buf, 4);
        put<uint64_t>(kv_buf, vs.size());
        for (auto v : vs) put<uint32_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_i32s(const std::string & k, const std::vector<int32_t> & vs) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9);
        put<uint32_t>(kv_buf, 5);
        put<uint64_t>(kv_buf, vs.size());
        for (auto v : vs) put<int32_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_u64s(const std::string & k, const std::vector<uint64_t> & vs) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9);
        put<uint32_t>(kv_buf, 10);
        put<uint64_t>(kv_buf, vs.size());
        for (auto v : vs) put<uint64_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_f32s(const std::string & k, const std::vector<float> & vs) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9);
        put<uint32_t>(kv_buf, 6);
        put<uint64_t>(kv_buf, vs.size());
        for (auto v : vs) put<float>(kv_buf, v);
        ++n_kv;
    }
    void add_tensor_decl(const std::string & name, const std::vector<uint64_t> & dims, uint32_t ggml_type = 0,
                         uint64_t byte_stride = 4) {
        put_str(tensor_buf, name);
        put<uint32_t>(tensor_buf, static_cast<uint32_t>(dims.size()));
        for (auto d : dims) put<uint64_t>(tensor_buf, d);
        put<uint32_t>(tensor_buf, ggml_type);
        put<uint64_t>(tensor_buf, next_off);
        next_off += byte_stride;
        ++n_tensors;
    }
    void write_header_only(const std::string & path) const {
        std::string hdr = "GGUF";
        put<uint32_t>(hdr, 3);
        put<uint64_t>(hdr, n_tensors);
        put<uint64_t>(hdr, n_kv);
        std::ofstream out(path, std::ios::binary);
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        out.write(kv_buf.data(), static_cast<std::streamsize>(kv_buf.size()));
        out.write(tensor_buf.data(), static_cast<std::streamsize>(tensor_buf.size()));
        // Align to 32 bytes so gguf_open() succeeds on metadata+header inspection without huge weight payloads.
        const size_t total = hdr.size() + kv_buf.size() + tensor_buf.size();
        const size_t pad = (32 - (total % 32)) % 32;
        std::string zeros(pad, '\0');
        out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
};

void populate_prod_config(MiniGgufWriter & w) {
    w.kv_str("general.architecture", "deepseek41");
    w.kv_u32("deepseek41.block_count", 40);
    w.kv_u32("deepseek41.embedding_length", 5120);
    w.kv_u32("deepseek41.context_length", 1048576);
    w.kv_u32("deepseek41.embedding_length_per_layer_input", 256);

    w.kv_u32("deepseek41.hyper_connection.count", 4);
    w.kv_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    w.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);

    w.kv_u32("deepseek41.attention.head_count", 64);
    w.kv_u32("deepseek41.attention.head_count_kv", 1);
    w.kv_u32("deepseek41.attention.key_length", 512);
    w.kv_u32("deepseek41.attention.value_length", 512);
    w.kv_u32("deepseek41.attention.q_lora_rank", 1280);
    w.kv_u32("deepseek41.attention.output_lora_rank", 1024);
    w.kv_u32("deepseek41.attention.output_group_count", 8);
    w.kv_u32("deepseek41.attention.sliding_window", 128);
    w.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
    w.kv_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);

    std::vector<uint32_t> ratios = {0, 0};
    for (int i = 0; i < 18; ++i) ratios.push_back(2);
    for (int i = 0; i < 20; ++i) ratios.push_back(1);
    for (int i = 0; i < 3; ++i) ratios.push_back(0);  // 43 entries as in the real GGUF
    w.kv_u32s("deepseek41.attention.compress_ratios", ratios);
    w.kv_u32s("deepseek41.attention.kv_source_layers", {2, 8, 14, 20});

    w.kv_u32("deepseek41.attention.indexer.head_count", 32);
    w.kv_u32("deepseek41.attention.indexer.key_length", 128);
    w.kv_u32("deepseek41.attention.indexer.top_k", 512);
    w.kv_u32s("deepseek41.attention.indexer.source_layers", {2, 8, 14, 20, 24, 28, 32, 36});
    w.kv_i32("deepseek41.attention.indexer.candidate_source_layer", 20);
    w.kv_u32("deepseek41.attention.indexer.candidate_block_size", 8);
    w.kv_u32("deepseek41.attention.indexer.candidate_top_k_blocks", 2048);

    w.kv_u32("deepseek41.rope.dimension_count", 64);
    w.kv_f32("deepseek41.rope.freq_base", 10000.0f);
    w.kv_str("deepseek41.rope.scaling.type", "yarn");
    w.kv_f32("deepseek41.rope.scaling.factor", 16.0f);
    w.kv_u32("deepseek41.rope.scaling.original_context_length", 65536);
    w.kv_f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    w.kv_f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);

    w.kv_u32s("deepseek41.ple.layers", {1, 14});
    w.kv_u32("deepseek41.ple.ngram_size", 4);
    w.kv_u32("deepseek41.ple.heads_per_ngram", 8);
    w.kv_u32("deepseek41.engram.pad_token_id", 2);
    std::vector<int32_t> tmap(129280);
    for (size_t i = 0; i < tmap.size(); ++i) tmap[i] = static_cast<int32_t>(i % 100000);
    w.kv_i32s("deepseek41.engram.token_map", tmap);
    w.kv_u64s("deepseek41.ple.layer_multipliers",
              {76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL,
               67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL});
    std::vector<uint64_t> hv(48, 16000057ULL), ho(48);
    uint64_t acc = 0;
    for (size_t i = 0; i < 48; ++i) {
        ho[i] = acc;
        acc += hv[i];
    }
    w.kv_u64s("deepseek41.ple.head_vocab_sizes", hv);
    w.kv_u64s("deepseek41.ple.head_offsets", ho);

    w.kv_u32("deepseek41.expert_count", 384);
    w.kv_u32("deepseek41.expert_used_count", 6);
    w.kv_u32("deepseek41.expert_shared_count", 1);
    w.kv_u32("deepseek41.expert_feed_forward_length", 2304);
    w.kv_u32("deepseek41.expert_gating_func", 4);
    w.kv_bool("deepseek41.expert_weights_norm", true);
    w.kv_f32("deepseek41.expert_weights_scale", 1.5f);
    w.kv_f32s("deepseek41.swiglu_clamp_exp", std::vector<float>(40, 10.0f));
    w.kv_f32s("deepseek41.swiglu_clamp_shexp", std::vector<float>(40, 10.0f));
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_ds41_arch_" + std::to_string(tqllm::os::process_id()));
    std::filesystem::create_directories(dir);

    {
        MiniGgufWriter w;
        populate_prod_config(w);
        const std::string meta_path = (dir / "meta.gguf").string();
        w.write_header_only(meta_path);

        check(tqllm::is_deepseek41_gguf(meta_path), "is_deepseek41_gguf detects deepseek41");
        const auto gf = tqllm::gguf_open(meta_path);
        const auto cfg = tqllm::deepseek41_parse_config(gf);
        check(cfg.block_count == 40, "block_count == 40");
        check(cfg.compress_ratios.size() == 40, "compress_ratios truncated to 40");
        check(cfg.layer_kv_source[2] == 2 && cfg.layer_kv_source[7] == 2, "layers 2..7 use kv source 2");
        check(cfg.layer_kv_source[19] == 14 && cfg.layer_kv_source[39] == 20, "layer 19->14, layer 39->20");
        check(cfg.layer_index_source[25] == 24 && cfg.layer_index_source[39] == 36, "index source mapping");
        check(cfg.layer_engram_index[1] == 0 && cfg.layer_engram_index[14] == 1 && cfg.layer_engram_index[0] == -1,
              "engram layers [1, 14]");
        check(cfg.ple_layer_multipliers[0] == 76632096046245ULL, "exact uint64 multiplier preserved");

        const auto specs = tqllm::deepseek41_required_tensors(cfg);
        // 4 global + 24 base per layer * 40 (960) + 16 kv_src + 3 comp_gate + 16 idx_src + 4 engram = 1003
        check(specs.size() == 1003, "required tensor count == 1003 (got " + std::to_string(specs.size()) + ")");

        // Layer split boundary invariants for 40-layer prod topology:
        // {1, 2, 8, 14, 20} are the only cuts that do not cross shared KV/index/candidate sources.
        const auto valid_cuts = tqllm::deepseek41_valid_split_points(cfg);
        const std::vector<uint32_t> expect_cuts = {1, 2, 8, 14, 20};
        check(valid_cuts == expect_cuts, "prod valid split points == {1,2,8,14,20}");

        std::vector<uint64_t> uniform_cost(40, 100);
        const auto sym2 = tqllm::deepseek41_choose_split_at(cfg, uniform_cost, {24ULL << 30, 24ULL << 30});
        check(sym2 == std::vector<uint32_t>{20}, "symmetric 2-GPU picks split at 20");
        const auto asym2 = tqllm::deepseek41_choose_split_at(cfg, uniform_cost, {12ULL << 30, 24ULL << 30});
        check(asym2 == std::vector<uint32_t>{14}, "1:2 asymmetric 2-GPU picks split at 14");
        const auto tri3 = tqllm::deepseek41_choose_split_at(cfg, uniform_cost, {10, 10, 20});
        check(tri3 == std::vector<uint32_t>({8, 20}), "3-GPU picks valid increasing split {8, 20}");

        tqllm::deepseek41_validate_split(cfg, tqllm::split_ranges(40, 2, {20}));
        for (uint32_t bad : {3u, 7u, 18u, 21u, 30u}) {
            bool threw = false;
            try {
                tqllm::deepseek41_validate_split(cfg, tqllm::split_ranges(40, 2, {bad}));
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            check(threw, "invalid split boundary " + std::to_string(bad) + " rejected");
        }

        // Full validation pass on a small complete GGUF whose tensor bytes fit cleanly in a tiny file.
        MiniGgufWriter full;
        full.kv_str("general.architecture", "deepseek41");
        full.kv_u32("deepseek41.block_count", 2);
        full.kv_u32("deepseek41.embedding_length", 16);
        full.kv_u32("deepseek41.context_length", 64);
        full.kv_u32("deepseek41.embedding_length_per_layer_input", 8);
        full.kv_u32("deepseek41.hyper_connection.count", 4);
        full.kv_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
        full.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
        full.kv_u32("deepseek41.attention.head_count", 4);
        full.kv_u32("deepseek41.attention.head_count_kv", 1);
        full.kv_u32("deepseek41.attention.key_length", 8);
        full.kv_u32("deepseek41.attention.value_length", 8);
        full.kv_u32("deepseek41.attention.q_lora_rank", 8);
        full.kv_u32("deepseek41.attention.output_lora_rank", 4);
        full.kv_u32("deepseek41.attention.output_group_count", 2);
        full.kv_u32("deepseek41.attention.sliding_window", 4);
        full.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
        full.kv_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
        full.kv_u32s("deepseek41.attention.compress_ratios", {0, 2});
        full.kv_u32s("deepseek41.attention.kv_source_layers", {1});
        full.kv_u32("deepseek41.attention.indexer.head_count", 2);
        full.kv_u32("deepseek41.attention.indexer.key_length", 8);
        full.kv_u32("deepseek41.attention.indexer.top_k", 4);
        full.kv_u32s("deepseek41.attention.indexer.source_layers", {1});
        full.kv_i32("deepseek41.attention.indexer.candidate_source_layer", -1);
        full.kv_u32("deepseek41.rope.dimension_count", 4);
        full.kv_f32("deepseek41.rope.freq_base", 10000.0f);
        full.kv_u32s("deepseek41.ple.layers", {1});
        full.kv_u32("deepseek41.ple.ngram_size", 4);
        full.kv_u32("deepseek41.ple.heads_per_ngram", 2);
        full.kv_u32("deepseek41.engram.pad_token_id", 0);
        full.kv_i32s("deepseek41.engram.token_map", {0, 1, 2, 3, 4, 5, 6, 7});
        full.kv_u64s("deepseek41.ple.layer_multipliers", {3, 5, 7, 9});
        full.kv_u64s("deepseek41.ple.head_vocab_sizes", {3, 5, 7, 11, 13, 17});
        full.kv_u64s("deepseek41.ple.head_offsets", {0, 3, 8, 15, 26, 39});
        full.kv_u32("deepseek41.expert_count", 4);
        full.kv_u32("deepseek41.expert_used_count", 2);
        full.kv_u32("deepseek41.expert_shared_count", 1);
        full.kv_u32("deepseek41.expert_feed_forward_length", 8);
        full.kv_u32("deepseek41.expert_gating_func", 4);
        full.kv_f32("deepseek41.expert_weights_scale", 1.5f);
        full.kv_f32s("deepseek41.swiglu_clamp_exp", {10.0f, 10.0f});
        full.kv_f32s("deepseek41.swiglu_clamp_shexp", {10.0f, 10.0f});

        MiniGgufWriter tmp_m = full;
        const std::string smeta = (dir / "small_meta.gguf").string();
        tmp_m.write_header_only(smeta);
        const auto scfg = tqllm::deepseek41_parse_config(tqllm::gguf_open(smeta));
        const auto sspecs = tqllm::deepseek41_required_tensors(scfg);
        MiniGgufWriter miss = full;
        for (size_t i = 0; i < sspecs.size(); ++i) {
            uint64_t ne = 1;
            for (auto d : sspecs[i].dims) ne *= d;
            const uint64_t stride = ((ne * 4 + 31) / 32) * 32;
            full.add_tensor_decl(sspecs[i].name, sspecs[i].dims, 0, stride);
            if (i + 1 < sspecs.size()) miss.add_tensor_decl(sspecs[i].name, sspecs[i].dims, 0, stride);
        }
        const std::string full_path = (dir / "full.gguf").string();
        full.write_header_only(full_path);
        std::filesystem::resize_file(full_path, std::filesystem::file_size(full_path) + full.next_off);
        const auto gf_full = tqllm::gguf_open(full_path);
        const auto vcfg = tqllm::deepseek41_validate_gguf(gf_full);
        check(vcfg.vocab_size == 8, "validated small vocab_size == 8");

        const std::string miss_path = (dir / "miss.gguf").string();
        miss.write_header_only(miss_path);
        std::filesystem::resize_file(miss_path, std::filesystem::file_size(miss_path) + miss.next_off);
        bool threw = false;
        try {
            (void)tqllm::deepseek41_validate_gguf(tqllm::gguf_open(miss_path));
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "missing tensor rejected");
    }

    std::filesystem::remove_all(dir);
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "deepseek41_arch: ok\n";
    return 0;
}
