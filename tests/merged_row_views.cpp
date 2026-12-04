// llama.cpp's merged shared-input tensors (attn_qkv_gate = attn_qkv rows then attn_gate rows, ...) read under the split names
// as zero-copy row views (MappedGguf::add_row_view, qwen4exp_merged_splits): a synthetic GGUF with a Q8_0 and an F32 merged
// tensor; each view's bytes are the source's row range, the shapes are the split ones, bad ranges are refused.
#include "gguf_mapped.hpp"
#include "models/qwen/qwen4exp/qwen4exp.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; } }
template <class T> void put(std::string & s, T v) { s.append(reinterpret_cast<const char *>(&v), sizeof(T)); }
void str(std::string & s, const std::string & v) { put<uint64_t>(s, v.size()); s += v; }
struct T { std::string name; uint32_t type; uint64_t cols, rows; std::string bytes; };
void write(const std::string & path, const std::vector<T> & ts) {
    std::string h = "GGUF"; put<uint32_t>(h, 3); put<uint64_t>(h, ts.size()); put<uint64_t>(h, 0);
    uint64_t off = 0;
    for (const auto & t : ts) {
        str(h, t.name); put<uint32_t>(h, 2); put<uint64_t>(h, t.cols); put<uint64_t>(h, t.rows); put<uint32_t>(h, t.type); put<uint64_t>(h, off);
        off += (t.bytes.size() + 31) / 32 * 32;
    }
    while (h.size() % 32) h += '\0';
    for (const auto & t : ts) { h += t.bytes; while (h.size() % 32) h += '\0'; }
    std::ofstream(path, std::ios::binary) << h;
}
std::string pattern(size_t n, int seed) { std::string s(n, 0); for (size_t i = 0; i < n; ++i) s[i] = char((i * 131 + seed) & 255); return s; }
}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "tqllm_merged_views";
    std::filesystem::create_directories(dir);
    const auto path = (dir / "m.gguf").string();
    // Q8_0: 34 B per 32 weights; 64 columns -> 68 B per row; 10 rows = 7 attn_qkv + 3 attn_gate
    const std::string q8 = pattern(68 * 10, 7), f32 = pattern(4 * 16 * 6, 3);
    write(path, {{"blk.0.attn_qkv_gate.weight", tqllm::GGML_Q8_0, 64, 10, q8}, {"blk.0.ssm_beta_alpha.weight", tqllm::GGML_F32, 16, 6, f32}});
    tqllm::MappedGguf f(path);
    f.add_row_view("blk.0.attn_qkv.weight", "blk.0.attn_qkv_gate.weight", 0, 7);
    f.add_row_view("blk.0.attn_gate.weight", "blk.0.attn_qkv_gate.weight", 7, 3);
    const auto a = f.tensor("blk.0.attn_qkv.weight"), b = f.tensor("blk.0.attn_gate.weight");
    check(a.size == 68 * 7 && std::memcmp(a.data, q8.data(), a.size) == 0, "Q8_0 view a = the first 7 rows");
    check(b.size == 68 * 3 && std::memcmp(b.data, q8.data() + 68 * 7, b.size) == 0, "Q8_0 view b = the last 3 rows");
    check(f.file().tensors.at("blk.0.attn_gate.weight").ne == std::vector<uint64_t>{64, 3}, "view shape [cols, rows]");
    check(a.data == f.tensor("blk.0.attn_qkv_gate.weight").data, "zero-copy: the view points into the mapping");
    bool threw = false;
    try { f.add_row_view("blk.0.bad.weight", "blk.0.attn_qkv_gate.weight", 8, 3); } catch (const std::exception &) { threw = true; }
    check(threw, "a range past the source's rows is refused");
    threw = false;
    try { f.add_row_view("blk.0.attn_gate.weight", "blk.0.attn_qkv_gate.weight", 0, 1); } catch (const std::exception &) { threw = true; }
    check(threw, "an existing name is refused");
    // the plan: Qwen4-35B-A3B rows (hc 4, ssm inner 32 x 128, 32 value heads), blocks 0 .. 40 (40 = MTP)
    const auto plan = tqllm::qwen4exp_merged_splits(41, 4, 4096, 32);
    check(plan.size() == 41 * 4, "four merges per block");
    check(plan[2].merged == "blk.0.attn_qkv_gate.weight" && plan[2].a == "blk.0.attn_qkv.weight" && plan[2].b == "blk.0.attn_gate.weight" &&
          plan[2].rows_b == 4096, "attn_qkv_gate: attn_qkv rows then 4096 attn_gate rows");
    check(plan[3].b == "blk.0.ssm_alpha.weight" && plan[3].rows_b == 32 && plan[0].b == "blk.0.hc_attn_inject.weight" && plan[0].rows_b == 4 &&
          plan[1].merged == "blk.0.hc_ffn_down_inject.weight", "beta/alpha and hc down/inject splits");
    check(plan.back().merged == "blk.40.ssm_beta_alpha.weight", "the MTP block is in the plan");
    std::filesystem::remove_all(dir);
    std::printf(failures ? "merged_row_views: %d failures\n" : "merged_row_views: ok\n", failures);
    return failures ? 1 : 0;
}
