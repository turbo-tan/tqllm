// tqSense GGUF reader (src/formats/weight/tqsense.hpp) on toy files: modes in file order with kind / rank / scale /
// provenance, add-on pairs and values found by name, factors read back (F16 A, BF16 B), and a malformed file refused (half a
// pair, a tensor of an unlisted mode, ranks or shapes that disagree, an unknown kind); a plain GGUF has no modes.
#include "gguf.hpp"
#include "tqsense.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include <unistd.h>

namespace {
int failures = 0;
void check(bool ok, const std::string & what) {
    if (!ok) { std::printf("FAIL: %s\n", what.c_str()); ++failures; }
}

struct Writer {  // GGUF v3: string / u32 / f32 / string-array keys, F32 / F16 / BF16 tensors (2-D: ne = {cols, rows})
    std::string kv; uint64_t nkv = 0;
    struct T { std::string name; uint32_t type; std::vector<uint64_t> ne; std::string data; };
    std::vector<T> ts;
    template <class V> static void put(std::string & s, V v) { s.append(reinterpret_cast<const char *>(&v), sizeof(v)); }
    static void str(std::string & s, const std::string & x) { put<uint64_t>(s, x.size()); s += x; }
    void s(const std::string & k, const std::string & v) { str(kv, k); put<uint32_t>(kv, 8); str(kv, v); ++nkv; }
    void u(const std::string & k, uint32_t v) { str(kv, k); put<uint32_t>(kv, 4); put<uint32_t>(kv, v); ++nkv; }
    void f(const std::string & k, float v) { str(kv, k); put<uint32_t>(kv, 6); put<float>(kv, v); ++nkv; }
    void strs(const std::string & k, const std::vector<std::string> & v) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 8); put<uint64_t>(kv, v.size());
        for (const auto & x : v) str(kv, x);
        ++nkv;
    }
    // values row-major [ne[1]][ne[0]], stored as `type` (0 F32, 1 F16, 30 BF16)
    void tensor(const std::string & name, uint32_t type, std::vector<uint64_t> ne, const std::vector<float> & v) {
        std::string d;
        for (float x : v) {
            if (type == 0) put<float>(d, x);
            else if (type == 30) { uint32_t b; std::memcpy(&b, &x, 4); put<uint16_t>(d, uint16_t((b + 0x7fffu + ((b >> 16) & 1u)) >> 16)); }
            else {  // F16: exact for the small dyadic values used here
                const float a = std::fabs(x);
                uint16_t h = x < 0 ? 0x8000 : 0;
                if (a != 0.f) { int e = 0; const float m = std::frexp(a, &e); h |= uint16_t(((e + 14) << 10) | uint16_t((m * 2.f - 1.f) * 1024.f)); }
                put<uint16_t>(d, h);
            }
        }
        ts.push_back({name, type, std::move(ne), d});
    }
    std::string write(const std::string & path) const {
        std::string h = "GGUF";
        put<uint32_t>(h, 3); put<uint64_t>(h, ts.size()); put<uint64_t>(h, nkv);
        h += kv;
        std::string data;
        for (const auto & t : ts) {
            while (data.size() % 32) data.push_back(0);
            str(h, t.name); put<uint32_t>(h, uint32_t(t.ne.size()));
            for (auto d : t.ne) put<uint64_t>(h, d);
            put<uint32_t>(h, t.type); put<uint64_t>(h, data.size());
            data += t.data;
        }
        while (h.size() % 32) h.push_back(0);
        std::ofstream(path, std::ios::binary) << h << data;
        return path;
    }
};

std::vector<float> seq(size_t n, float step) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = float(int(i % 7) - 3) * step;
    return v;
}

// a valid file: base matrix blk.0.attn_qkv.weight (4 rows x 8 cols) and a norm; mode decide (causal, rank 2 add-on,
// its own norm); mode embed (embedding, its projection); `tweak` edits the writer before it is written
Writer toy(const std::function<void(Writer &)> & tweak = {}, const std::string & embed_kind = "embedding") {
    Writer w;
    w.s("general.architecture", "qwen35");
    w.u("tqsense.version", 1);
    w.strs("tqsense.modes", {"decide", "embed"});
    w.s("tqsense.decide.kind", "causal"); w.u("tqsense.decide.rank", 2); w.f("tqsense.decide.scale", 1.f);
    w.s("tqsense.decide.source", "ck_v5"); w.s("tqsense.decide.sha256", std::string(64, 'a'));
    w.s("tqsense.embed.kind", embed_kind); w.u("tqsense.embed.rank", 3);
    w.u("tqsense.embed.pplx.embedding_length", 2);
    w.tensor("blk.0.attn_qkv.weight", 0, {8, 4}, seq(32, 0.25f));
    w.tensor("blk.0.ssm_norm.weight", 0, {8}, seq(8, 0.5f));
    w.tensor("tqsense.decide.blk.0.attn_qkv.weight.lora_a", 1, {8, 2}, seq(16, 0.125f));
    w.tensor("tqsense.decide.blk.0.attn_qkv.weight.lora_b", 30, {2, 4}, seq(8, 0.5f));
    w.tensor("tqsense.decide.blk.0.ssm_norm.weight", 0, {8}, seq(8, 0.75f));
    w.tensor("tqsense.embed.contextual.projection.weight", 0, {8, 2}, seq(16, 1.f));
    if (tweak) tweak(w);
    return w;
}
bool refused(const std::string & path) {
    try { tqllm::tqsense_modes(tqllm::gguf_open(path)); } catch (const std::exception &) { return true; }
    return false;
}
}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("tqsense_format_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    auto path = [&](const char * n) { return (dir / n).string(); };

    const auto f = tqllm::gguf_open(toy().write(path("ok.gguf")));
    check(tqllm::is_tqsense(f), "is_tqsense");
    const auto modes = tqllm::tqsense_modes(f);
    check(modes.size() == 2 && modes[0].name == "decide" && modes[1].name == "embed", "modes in file order");
    if (modes.size() == 2) {
        const auto & d = modes[0];
        check(d.kind == "causal" && d.rank == 2 && d.scale == 1.f && d.source == "ck_v5" && d.sha256.size() == 64, "decide metadata");
        check(d.lora.size() == 1 && d.lora.count("blk.0.attn_qkv.weight"), "decide: one add-on, by base name");
        check(d.values.size() == 1 && d.values.count("blk.0.ssm_norm.weight"), "decide: its own norm");
        const auto t = tqllm::tqsense_lora(f, d, "blk.0.attn_qkv.weight");
        check(t.rows == 4 && t.cols == 8 && t.rank == 2, "add-on shape rows 4, cols 8, rank 2");
        check(t.a == seq(16, 0.125f) && t.b == seq(8, 0.5f), "factors read back (F16 A, BF16 B)");
        check(tqllm::tqsense_value(f, d, "blk.0.ssm_norm.weight") == seq(8, 0.75f), "value read back");
        check(modes[1].kind == "embedding" && modes[1].values.count("contextual.projection.weight") && modes[1].lora.empty(),
              "embed: projection as a value of a name the base does not have");
        check(f.num(modes[1].key("pplx.embedding_length")) == 2, "embed: pooling metadata under the mode");
    }
    {   // a plain qwen35 GGUF
        Writer w;
        w.s("general.architecture", "qwen35");
        w.tensor("blk.0.attn_qkv.weight", 0, {8, 4}, seq(32, 0.25f));
        check(tqllm::tqsense_modes(tqllm::gguf_open(w.write(path("plain.gguf")))).empty(), "a plain GGUF: no modes");
    }
    auto drop = [](const std::string & name) {
        return [name](Writer & w) { for (size_t i = 0; i < w.ts.size(); ++i) if (w.ts[i].name == name) { w.ts.erase(w.ts.begin() + long(i)); break; } };
    };
    check(refused(toy(drop("tqsense.decide.blk.0.attn_qkv.weight.lora_b")).write(path("half.gguf"))), "half a pair refused");
    check(refused(toy([](Writer & w) { w.tensor("tqsense.other.blk.0.ssm_norm.weight", 0, {8}, seq(8, 1.f)); }).write(path("unlisted.gguf"))),
          "a tensor of an unlisted mode refused");
    check(refused(toy([](Writer & w) {
              for (auto & t : w.ts) if (t.name == "tqsense.decide.blk.0.attn_qkv.weight.lora_b") t = {t.name, 0, {3, 4}, std::string(48, '\0')};
          }).write(path("rank.gguf"))), "factors whose ranks disagree refused");
    check(refused(toy([](Writer & w) {
              for (auto & t : w.ts) if (t.name == "tqsense.decide.blk.0.attn_qkv.weight.lora_b") t = {t.name, 0, {2, 5}, std::string(40, '\0')};
          }).write(path("shape.gguf"))), "an add-on whose rows differ from the base's refused");
    check(refused(toy([](Writer & w) { w.tensor("tqsense.decide.blk.9.ffn_up.weight.lora_a", 0, {8, 2}, seq(16, 1.f));
                                       w.tensor("tqsense.decide.blk.9.ffn_up.weight.lora_b", 0, {2, 4}, seq(8, 1.f)); }).write(path("nobase.gguf"))),
          "an add-on of a tensor the base does not have refused");
    check(refused(toy({}, "pooling").write(path("kind.gguf"))), "an unknown kind refused");
    std::filesystem::remove_all(dir);
    std::printf(failures ? "tqsense-format-reader: FAIL\n" : "tqsense-format-reader: PASS\n");
    return failures ? 1 : 0;
}
