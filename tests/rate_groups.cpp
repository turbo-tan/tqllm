// Rate groups of an expert stack (docs/reference/formats.md "Rate groups"): every expert of a toy file read through the
// group map has the type and bytes it was written with, a stack without a map reads as before, and a file whose groups
// and map disagree is refused. No GPU.
#include "dequant.hpp"
#include "gguf.hpp"
#include "gguf_mapped.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace tqllm;
namespace {
struct Tensor { std::string name; uint32_t type; std::vector<uint64_t> ne; std::vector<char> bytes; };
constexpr int kExperts = 7, kCols = 512, kRows = 4;
const std::string kStack = "blk.0.ffn_down_exps.weight";

void write(const std::string & path, const std::vector<Tensor> & tensors) {
    std::ofstream o(path, std::ios::binary);
    const auto put = [&](auto v) { o.write(reinterpret_cast<const char *>(&v), sizeof v); };
    const auto str = [&](const std::string & s) { put(uint64_t(s.size())); o << s; };
    o << "GGUF"; put(uint32_t(3)); put(uint64_t(tensors.size())); put(uint64_t(1));
    str("tqllm.fnt.code"); put(uint32_t(8)); str("fnt-c2w16-v1");
    uint64_t at = 0;
    for (const auto & t : tensors) {
        str(t.name); put(uint32_t(t.ne.size()));
        for (const uint64_t n : t.ne) put(n);
        put(t.type); put(at); at += (t.bytes.size() + 31) / 32 * 32;
    }
    while (o.tellp() % 32) o.put(0);
    for (const auto & t : tensors) { o.write(t.bytes.data(), std::streamsize(t.bytes.size())); while (o.tellp() % 32) o.put(0); }
}
size_t expert_bytes(uint32_t type) {
    uint64_t el = 0, by = 0;
    if (!gguf_block_layout(type, el, by)) throw std::runtime_error("no layout");
    return size_t(kRows * kCols / el * by);
}
std::vector<char> payload(uint32_t type, int expert) {
    std::mt19937 rng(type * 64u + unsigned(expert));
    std::vector<char> b(expert_bytes(type));
    for (char & c : b) c = char(rng());
    for (size_t g = 0; g < b.size(); g += b.size() / kRows) { const uint16_t s = float_to_half(0.01f * float(expert + 1)); std::memcpy(b.data() + g, &s, 2); }
    return b;
}
std::vector<Tensor> stack(const std::string & name, const std::vector<uint32_t> & types, const std::vector<char> & group) {
    std::vector<Tensor> out;
    for (size_t g = 0; g < types.size(); ++g) {
        Tensor t{g ? name + "." + std::to_string(g) : name, types[g], {kCols, kRows, 0}, {}};
        for (int e = 0; e < kExperts; ++e)
            if (size_t(group[size_t(e)]) == g) { const auto b = payload(types[g], e); t.bytes.insert(t.bytes.end(), b.begin(), b.end()); ++t.ne[2]; }
        out.push_back(std::move(t));
    }
    out.push_back({name + ".group", GGML_I8, {kExperts}, group});
    return out;
}
}  // namespace

int main(int argc, char ** argv) {
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/rate_groups_test.gguf";
    int fails = 0;
    const auto check = [&](bool ok, const std::string & what) { if (!ok) { ++fails; std::printf("FAIL %s\n", what.c_str()); } };
    const std::vector<uint32_t> types{GGML_FNT6G512, GGML_FNT4G512, GGML_FNT2G512};
    const std::vector<char> group{1, 0, 2, 1, 1, 2, 0};
    {
        write(path, stack(kStack, types, group));
        const MappedGguf map(path);
        const auto & t = map.file().tensors.at(kStack);
        check(gguf_expert_count(t) == kExperts, "expert count");
        for (int e = 0; e < kExperts; ++e) {
            const uint32_t type = types[size_t(group[size_t(e)])];
            const auto want = payload(type, e);
            const auto got = map.expert(kStack, uint64_t(e));
            check(gguf_expert_type(t, uint64_t(e)) == type, "type of expert " + std::to_string(e));
            check(got.size == want.size() && !std::memcmp(got.data, want.data(), want.size()), "bytes of expert " + std::to_string(e));
            std::vector<float> a(kRows * kCols), b(a.size());
            dequantize_host(gguf_expert_type(t, uint64_t(e)), got.data, a.data(), int64_t(a.size()));
            dequantize_host(type, want.data(), b.data(), int64_t(b.size()));
            check(!std::memcmp(a.data(), b.data(), a.size() * 4), "weights of expert " + std::to_string(e));
        }
        for (const auto & [name, tensor] : map.file().tensors) { map.warm_tensor(name, 1); map.release_tensor(name); }
        bool threw = false;
        try { (void) map.tensor(kStack); } catch (const std::exception &) { threw = true; }
        check(threw, "a grouped stack has no single payload");
    }
    {
        auto one = stack(kStack, {GGML_FNT4G512}, std::vector<char>(kExperts, 0));
        one.pop_back();  // no map
        write(path, one);
        const MappedGguf map(path);
        const auto & t = map.file().tensors.at(kStack);
        check(!t.rate_groups && gguf_expert_type(t, 3) == GGML_FNT4G512 && map.tensor(kStack).size == kExperts * expert_bytes(GGML_FNT4G512), "a stack of one rate");
    }
    const auto refused = [&](const char * what, const std::function<void(std::vector<Tensor> &)> & damage) {
        auto t = stack(kStack, types, group);
        damage(t);
        write(path, t);
        try { (void) gguf_open_shard(path); } catch (const std::exception &) { return; }
        check(false, std::string("accepted: ") + what);
    };
    refused("a map that miscounts a group", [](auto & t) { t.back().bytes[0] = 0; });
    refused("a group that does not exist", [](auto & t) { t.back().bytes[0] = 3; });
    refused("a map without the stack", [](auto & t) { t.erase(t.begin()); });
    refused("a map with one group", [](auto & t) { t.erase(t.begin() + 1, t.begin() + 3); });
    refused("a map of another type", [](auto & t) { t.back().type = GGML_I16; t.back().bytes.resize(2 * kExperts); });
    refused("groups not widest first", [](auto & t) { std::swap(t[0].name, t[2].name); });
    refused("gate and up with different maps", [&](auto & t) {
        auto other = group;
        std::swap(other[0], other[1]);
        t = stack("blk.0.ffn_gate_exps.weight", types, group);
        for (auto & u : stack("blk.0.ffn_up_exps.weight", types, other)) t.push_back(u);
    });
    std::remove(path.c_str());
    std::printf("RATE_GROUPS %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
