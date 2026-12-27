// Layout regression + real-file cross-check for gguf_block_layout / tensor_bytes.
//
// Two independent gates:
//
// 1. REFACTOR SAFETY. tensor_bytes() was rewritten to go through gguf_block_layout(). This
//    re-derives the ORIGINAL hardcoded per-type byte sizes (the values that shipped before the
//    MoE work, for the dense qwen35/qwen2 path) and requires exact equality, so adding the
//    2-bit types cannot silently change how an existing checkpoint is sized.
//
// 2. REAL-FILE CROSS-CHECK. The block sizes were verified against the only MoE checkpoint on
//    the fleet (GLM-5.3-Flash TQ3_4S, 4 shards, .55). That verification is encoded here as
//    data: the expert tensor shapes observed in shard 1, and the measured per-type byte totals
//    from the same shard. If (shape / block_elems * block_bytes * count) does not reproduce the
//    measured total, the block size is wrong. This is a much stronger check than synthetic
//    blocks because it is the actual file.
//
// Host only: no CUDA, no GPU, no model download (the numbers are recorded constants).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <vector>

#include "gguf.hpp"

using tqllm::GgmlType;

static int failures = 0;

// The tensor_bytes() table as it stood before the refactor, INCLUDING the five formats added
// on feat/multi-slot after the MoE work branched (Q3_K, Q5_K, IQ3_XXS, IQ3_S, IQ4_XS). This
// list is what the refactor must reproduce byte-for-byte; if a format is added upstream and not
// here, gate 1 will not catch its loss, so update both together.
struct Legacy { uint32_t type; uint64_t block; uint64_t per_block; };
static const Legacy LEGACY[] = {
    {GgmlType::GGML_F32,     1,   4},
    {GgmlType::GGML_F16,     1,   2},
    {GgmlType::GGML_BF16,    1,   2},
    {GgmlType::GGML_Q4_0,    32,  18},
    {GgmlType::GGML_Q8_0,    32,  34},
    {GgmlType::GGML_Q2_K,    256, 84},
    {GgmlType::GGML_Q3_K,    256, 110},
    {GgmlType::GGML_Q4_K,    256, 144},
    {GgmlType::GGML_Q5_K,    256, 176},
    {GgmlType::GGML_Q6_K,    256, 210},
    {GgmlType::GGML_IQ2_XXS, 256, 66},
    {GgmlType::GGML_IQ2_XS,  256, 74},
    {GgmlType::GGML_IQ1_S,   256, 50},
    {GgmlType::GGML_IQ4_NL,  32,  18},
    {GgmlType::GGML_IQ1_M,   256, 56},
    {GgmlType::GGML_IQ3_XXS, 256, 98},
    {GgmlType::GGML_IQ3_S,   256, 110},
    {GgmlType::GGML_IQ2_S,   256, 82},
    {GgmlType::GGML_IQ4_XS,  256, 136},
    {GgmlType::GGML_TQ3_4S,  32,  16},
    {GgmlType::GGML_TQ4,     128, 66},
    {GgmlType::GGML_TQ3,     128, 50},
};

static void check_layout_matches_legacy() {
    printf("-- gate 1: refactor safety (existing dense-path types unchanged) --\n");
    for (const auto & L : LEGACY) {
        uint64_t elems = 0, bytes = 0;
        const bool ok = tqllm::gguf_block_layout(L.type, elems, bytes);
        if (!ok) {
            printf("   FAIL type %u: gguf_block_layout returned false (was supported)\n", L.type);
            ++failures;
            continue;
        }
        if (elems != L.block || bytes != L.per_block) {
            printf("   FAIL type %u: got (%llu,%llu) expected (%llu,%llu)\n", L.type,
                   (unsigned long long) elems, (unsigned long long) bytes,
                   (unsigned long long) L.block, (unsigned long long) L.per_block);
            ++failures;
            continue;
        }
        // And the byte count for a realistic tensor size must match the legacy formula.
        const uint64_t n = L.block * 37;  // an arbitrary whole number of blocks
        const uint64_t expect = n / L.block * L.per_block;
        uint64_t blk, bpb;
        tqllm::gguf_block_layout(L.type, blk, bpb);
        const uint64_t got = n / blk * bpb;
        if (got != expect) {
            printf("   FAIL type %u: n=%llu bytes got %llu expected %llu\n", L.type,
                   (unsigned long long) n, (unsigned long long) got,
                   (unsigned long long) expect);
            ++failures;
        }
    }
    printf("   %zu legacy types checked\n", sizeof(LEGACY) / sizeof(LEGACY[0]));
}

static void check_fitq_layout() {
    using namespace tqllm;
    constexpr uint32_t ids[] = {GGML_FITQ_T2, GGML_FITQ_T2P5, GGML_FITQ_T3, GGML_FITQ_T3P5,
                                GGML_FITQ_T4, GGML_FITQ_T5, GGML_FITQ_T6, GGML_FITQ_PLAIN8};
    constexpr uint64_t sizes[] = {64, 80, 96, 112, 128, 160, 192, 256};
    static_assert(GGML_FITQ_EXPS == 350 && GGML_FITQ_INT8ROW == 359 && GGML_FITQ_PACKEDROW == 360);
    for (size_t i = 0; i < std::size(ids); ++i) {
        uint64_t elems = 0, bytes = 0;
        if (ids[i] == 351 + i && gguf_block_layout(ids[i], elems, bytes) && elems == 256 && bytes == sizes[i] &&
            gguf_tensor_bytes(ids[i], {64, 16}, "FITQ streams") == 4 * bytes) continue;
        std::printf("   FAIL FITQ stream layout %u\n", ids[i]);
        ++failures;
    }
    static_assert(GGML_FITQ2_EXPS == 361 && GGML_FITQ2_FQ3P5 == 362 && GGML_FITQ2_FQ5 == 363 &&
                  GGML_FITQ2_FQ6 == 364 && GGML_FITQ2_PLAIN8 == 365 && GGML_FITQ2_FQ0P5 == 366 &&
                  GGML_FITQ2_FQ5P5 == 377);
    if (gguf_is_fitq2(GGML_FITQ_PACKEDROW) || !gguf_is_fitq2(GGML_FITQ2_EXPS) || !gguf_is_fitq2(GGML_FITQ2_PLAIN8) ||
        !gguf_is_fitq2(GGML_FITQ2_FQ5P5) || gguf_is_fitq2(GGML_FITQ2_FQ5P5 + 1)) {
        std::printf("   FAIL gguf_is_fitq2 boundaries\n");
        ++failures;
    }
    for (auto type : {GGML_FITQ_EXPS, GGML_FITQ_INT8ROW, GGML_FITQ_PACKEDROW}) {
        uint64_t elems, bytes;
        if (!gguf_block_layout(type, elems, bytes)) continue;
        std::printf("   FAIL FITQ builder-owned layout %u\n", type);
        ++failures;
    }
    for (uint32_t type = GGML_FITQ2_EXPS; type <= GGML_FITQ2_FQ5P5; ++type) {
        uint64_t elems, bytes;
        if (gguf_block_layout(type, elems, bytes)) {
            std::printf("   FAIL FITQ2 builder-owned layout %u\n", type);
            ++failures;
        }
        try {
            (void) gguf_tensor_bytes(type, {128, 128}, "fitq2");
            std::printf("   FAIL gguf_tensor_bytes accepted FITQ2 %u\n", type);
            ++failures;
        } catch (const std::exception &) {
        }
    }
}

// Observed in GLM-5.3-Flash-TQ3_4S.gguf-00001-of-00004.gguf (read-only header parse,
// 2026-09-29).
struct Observed {
    const char * what;
    uint32_t type;
    uint64_t d0, d1, d2;   // expert tensor dims [cols, rows, n_experts]
    uint64_t count;        // how many such tensors in shard 1
    double measured_gib;   // measured per-type total for shard 1, in GiB
};

static void check_real_file() {
    printf("-- gate 2: real-file cross-check (GLM-5.3-Flash shard 1/4) --\n");

    // IQ2_S in shard 1 is exactly ffn_gate_exps (11) + ffn_up_exps (11), both [4096,2048,288].
    // Q2_K  in shard 1 is exactly ffn_down_exps (11), [2048,4096,288].
    const Observed IQ2S{"IQ2_S gate+up experts", GgmlType::GGML_IQ2_S, 4096, 2048, 288, 22, 15.86};
    const Observed Q2K {"Q2_K down experts",      GgmlType::GGML_Q2_K,  2048, 4096, 288, 11,  8.12};

    for (const auto & o : {IQ2S, Q2K}) {
        uint64_t elems = 0, bpb = 0;
        if (!tqllm::gguf_block_layout(o.type, elems, bpb)) {
            printf("   FAIL %s: type %u unsupported\n", o.what, o.type);
            ++failures;
            continue;
        }
        const uint64_t n = o.d0 * o.d1 * o.d2;
        if (n % elems) {
            printf("   FAIL %s: n=%llu not divisible by block %llu\n", o.what,
                   (unsigned long long) n, (unsigned long long) elems);
            ++failures;
            continue;
        }
        const double per_tensor = double(n / elems * bpb);
        const double total = per_tensor * double(o.count);
        const double total_gib = total / double(1024ull * 1024ull * 1024ull);
        const double rel = (total_gib > o.measured_gib)
                               ? (total_gib - o.measured_gib) / o.measured_gib
                               : (o.measured_gib - total_gib) / o.measured_gib;
        printf("   %-26s per_tensor=%llu B x %llu = %.3f GiB, measured %.2f GiB, rel diff %.4f%%\n",
               o.what, (unsigned long long) per_tensor, (unsigned long long) o.count,
               total_gib, o.measured_gib, rel * 100.0);
        // The measured totals are printed to 2 decimals, so allow 0.5% - far tighter than a
        // wrong block size (84 vs 82 bytes is a 2.4% error and would be caught).
        if (rel > 0.005) {
            printf("   FAIL %s: predicted bytes do not reproduce the measured file total\n", o.what);
            ++failures;
        }
    }

    // Negative control: swapping the two block sizes must FAIL the check, proving gate 2 has
    // discriminating power rather than passing for any plausible number.
    const uint64_t n_iq2s = 4096ull * 2048ull * 288ull;
    const double wrong = double(n_iq2s / 256 * 84) * 22.0 / double(1024ull*1024ull*1024ull);
    const double rel_wrong = (wrong - 15.86) / 15.86;
    printf("   negative control: IQ2_S sized as Q2_K (84 B) would predict %.3f GiB (%.2f%% off) -> %s\n",
           wrong, rel_wrong * 100.0, rel_wrong > 0.005 ? "correctly rejected" : "NOT REJECTED");
    if (rel_wrong <= 0.005) {
        printf("   FAIL: negative control did not discriminate\n");
        ++failures;
    }
}

static void write_dummy_split_gguf(const std::filesystem::path & path, uint64_t split_no, uint64_t split_count,
                                   uint64_t total_tensors, const std::string & tensor_name, uint32_t tensor_type,
                                   uint64_t n0, uint64_t n1, uint64_t payload_bytes = 0) {
    std::vector<char> buf;
    auto push_bytes = [&](const void * p, size_t n) {
        const auto * c = static_cast<const char *>(p);
        buf.insert(buf.end(), c, c + n);
    };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
    auto push_str = [&](const std::string & s) { push_u64(s.size()); push_bytes(s.data(), s.size()); };
    push_bytes("GGUF", 4);
    push_u32(3);
    push_u64(1);
    push_u64(3);
    for (const auto & kv : std::vector<std::pair<std::string, uint64_t>>{
             {"split.no", split_no}, {"split.count", split_count}, {"split.tensors.count", total_tensors}}) {
        push_str(kv.first);
        push_u32(10);  // uint64
        push_u64(kv.second);
    }
    push_str(tensor_name);
    push_u32(2);
    push_u64(n0);
    push_u64(n1);
    push_u32(tensor_type);
    push_u64(0);
    while (buf.size() % 32) buf.push_back(0);
    const uint64_t payload = payload_bytes ? payload_bytes : tqllm::gguf_tensor_bytes(tensor_type, {n0, n1}, tensor_name);
    buf.resize(buf.size() + size_t(payload), 0);
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out.write(buf.data(), std::streamsize(buf.size()));
}

static void check_split_ngram_fallback() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("tqllm_gsq_rco_split_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    const fs::path s0 = tmp / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
    const fs::path s1_q8 = tmp / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf";
    const fs::path s1_bf16 = tmp / "ngram" / "Qwen4-35B-A3B-ngram-BF16.gguf";
    write_dummy_split_gguf(s0, 0, 2, 2, "token_embd.weight", GgmlType::GGML_BF16, 32, 2);
    write_dummy_split_gguf(s1_q8, 1, 2, 2, "per_layer_token_embd.weight", GgmlType::GGML_Q8_0, 32, 2);
    write_dummy_split_gguf(s1_bf16, 1, 2, 2, "per_layer_token_embd.weight", GgmlType::GGML_BF16, 32, 4);
    try {
        const auto paths = tqllm::gguf_split_paths(s0.string());
        if (paths.size() != 2 || paths[0] != s0.string() || paths[1] != s1_q8.string()) {
            printf("   FAIL split ngram fallback: got %zu paths\n", paths.size());
            ++failures;
        }
        const auto opened = tqllm::gguf_open(s0.string());
        if (opened.tensors.size() != 2 || !opened.tensors.count("per_layer_token_embd.weight") ||
            opened.tensors.at("per_layer_token_embd.weight").type != GgmlType::GGML_Q8_0) {
            printf("   FAIL gguf_open ngram fallback tensors=%zu\n", opened.tensors.size());
            ++failures;
        }
        // Canonical -00002-of-00002.gguf takes precedence when present.
        const fs::path s1_canon = tmp / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf";
        write_dummy_split_gguf(s1_canon, 1, 2, 2, "per_layer_token_embd.weight", GgmlType::GGML_BF16, 32, 2);
        const auto canon_paths = tqllm::gguf_split_paths(s0.string());
        if (canon_paths.size() != 2 || canon_paths[1] != s1_canon.string()) {
            printf("   FAIL split canonical precedence\n");
            ++failures;
        }
        // #225: a split whose shards hold RCO type-42 experts resolves with the default dialect (direct --model shard 1)
        const fs::path r0 = tmp / "rco" / "Qwen3.8-Flash-Next-RCO-00001-of-00002.gguf";
        const fs::path r1 = tmp / "rco" / "Qwen3.8-Flash-Next-RCO-00002-of-00002.gguf";
        write_dummy_split_gguf(r0, 0, 2, 2, "blk.0.ffn_down_exps.weight", 42, 64, 2, 2 * 18);
        write_dummy_split_gguf(r1, 1, 2, 2, "blk.1.ffn_down_exps.weight", 42, 64, 2, 2 * 18);
        const auto rco_paths = tqllm::gguf_split_paths(r0.string());
        if (rco_paths.size() != 2 || rco_paths[1] != r1.string()) {
            printf("   FAIL split paths over type-42 shards\n");
            ++failures;
        }
        printf("   ngram split shard fallback: OK\n");
    } catch (const std::exception & e) {
        printf("   FAIL split ngram fallback threw: %s\n", e.what());
        ++failures;
    }
    fs::remove_all(tmp);
}

int main() {
    check_layout_matches_legacy();
    check_fitq_layout();
    check_real_file();
    check_split_ngram_fallback();
    if (failures) {
        printf("\nFAIL: %d check(s)\n", failures);
        return 1;
    }
    printf("\nPASS: layout table matches the pre-refactor sizes and reproduces the real file\n");
    return 0;
}
