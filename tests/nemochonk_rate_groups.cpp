// Rate groups in a NemoChonk file (rate_group_slots.hpp): up (groups of 768) and down (512) each with a map of its own become
// expert slots that hold the stored bytes, the plan counts every expert at its own size, and what does not fit is refused.
// Part of test-nemochonk-plan (no GPU).
#include "nemochonk_mini_model.hpp"

#include "dequant.hpp"
#include "fnt_slots.hpp"
#include "nemochonk_plan.hpp"
#include "rate_group_slots.hpp"

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nemochonk_test {
namespace {
using namespace tqllm;
constexpr int kLatent = 768, kFf = 512, kExperts = MiniDims::n_exp;

std::vector<char> expert(Rng & rng, uint32_t type) {
    const size_t group = size_t(gguf_fnt_group(type)), block = 2 + group / 16 * size_t(gguf_fnt_kb(type));
    std::vector<char> b(size_t(kLatent) * size_t(kFf) / group * block);
    for (size_t i = 0; i < b.size(); ++i) b[i] = char(rng.next_u32() & 255u);
    for (size_t i = 0; i < b.size(); i += block) { const uint16_t s = float_to_half(0.05f + float(i % 7) * 0.01f); std::memcpy(b.data() + i, &s, 2); }
    return b;
}
struct Side { std::vector<uint32_t> types; std::vector<char> map; std::vector<std::vector<char>> experts; };
Side side(Rng & rng, std::vector<uint32_t> types, std::vector<char> map) {
    Side s{std::move(types), std::move(map), {}};
    for (char g : s.map) s.experts.push_back(expert(rng, s.types[size_t(g)]));
    return s;
}
bool threw(const std::function<void()> & f) {
    try { f(); } catch (const std::exception &) { return true; }
    return false;
}
}  // namespace

void run_nemochonk_rate_group_tests(const std::filesystem::path & dir) {
    Rng rng{0x51ed270b7a1c3e55ull};
    const Side up = side(rng, {GGML_FNT5G768, GGML_FNT3G768, GGML_FNT2G768}, {2, 0, 1, 2, 1, 2});
    const Side down = side(rng, {GGML_FNT6G512, GGML_FNT4G512, GGML_FNT2G512}, {1, 2, 2, 0, 1, 2});
    const auto path = dir / "nemochonk_rate_groups.gguf";
    const auto file = [&](const std::function<void(GgufWriter &, const std::string &)> & add) {
        GgufWriter g = mini_nemochonk(kLatent, kFf, 64, [&](GgufWriter & w, Rng &, const std::string & prefix) { add(w, prefix); });
        g.kv_str("tqllm.fnt.code", "fnt-c2w16-v1");
        g.write(path);
        return gguf_open(path.string());
    };
    const std::string un = "blk." + std::to_string(MiniDims::moe_block) + ".ffn_up_exps.weight",
                      dn = "blk." + std::to_string(MiniDims::moe_block) + ".ffn_down_exps.weight";
    const auto check_side = [&](const GgufTensor & t, const Side & s, int rows, int cols, uint32_t bank) {
        const int group = gguf_fnt_group(s.types[0]);
        CHECK(t.type == bank && !t.rate_groups && t.slot_bytes == fnt_slot_bytes(rows, cols, gguf_fnt_kb(s.types[0]), group));
        CHECK(t.slice_layouts && int(t.slice_layouts->size()) == kExperts && gguf_expert_count(t) == uint64_t(kExperts));
        for (int e = 0; e < kExperts; ++e) {
            const uint32_t type = s.types[size_t(s.map[size_t(e)])];
            const auto want = fnt_slot(s.experts[size_t(e)].data(), s.experts[size_t(e)].size(), type, rows, cols, size_t(t.slot_bytes));
            CHECK((*t.slice_layouts)[size_t(e)] == gguf_fnt_kb(type) && t.make_slice(uint64_t(e)) == want);
            std::vector<char> direct(size_t(t.slot_bytes), char(0x5a));  // over what another expert left in the slot
            t.read_slice_body(uint64_t(e), direct.data(), direct.size(), /*drop_pages=*/true);
            CHECK(direct == want);
        }
        std::vector<char> small(size_t(t.slot_bytes) - 16);
        CHECK(threw([&] { t.read_slice_body(0, small.data(), small.size(), false); }));
        CHECK(threw([&] { (void)t.make_slice(uint64_t(kExperts)); }));
    };
    const auto check_plan = [&](const GgufFile & g, const Side & u, const Side & d) {
        const NemoChonkConfig cfg = nemochonk_parse_config(g);
        nemochonk_validate_schema(g, cfg);
        const auto b = nemochonk_layer_bank(g.tensors.at(un), g.tensors.at(dn), cfg);
        size_t own = 0;
        for (int e = 0; e < kExperts; ++e)
            own += fnt_slot_bytes(kFf, kLatent, gguf_fnt_kb(u.types[size_t(u.map[size_t(e)])]), 768) +
                   fnt_slot_bytes(kLatent, kFf, gguf_fnt_kb(d.types[size_t(d.map[size_t(e)])]), 512);
        CHECK(b.sized && b.slot == g.tensors.at(un).slot_bytes + g.tensors.at(dn).slot_bytes);
        CHECK(b.at(kExperts) == own && own < b.slot * size_t(kExperts));
        CHECK(nemochonk_plan_vram(g, cfg, 64).routed_expert_bytes == own);
    };
    const auto both = [&](GgufWriter & w, const std::string & p) {
        add_rate_groups(w, p + "ffn_up_exps.weight", kLatent, kFf, up.types, up.map, up.experts);
        add_rate_groups(w, p + "ffn_down_exps.weight", kFf, kLatent, down.types, down.map, down.experts);
    };
    {
        GgufFile g = file(both);
        const NemoChonkConfig cfg = nemochonk_parse_config(g);
        CHECK(threw([&] { nemochonk_validate_schema(g, cfg); }));  // an engine that skipped the slots would read one rate for all
        rate_groups_as_slots(g);
        check_side(g.tensors.at(un), up, kFf, kLatent, GGML_FNT_SLOTS768);
        check_side(g.tensors.at(dn), down, kLatent, kFf, GGML_FNT_SLOTS);
        check_plan(g, up, down);
    }
    {   // one rate up, three down: up becomes slots of its one rate
        const Side one = side(rng, {GGML_FNT2G768}, std::vector<char>(size_t(kExperts), 0));
        GgufFile g = file([&](GgufWriter & w, const std::string & p) {
            std::vector<char> all;
            for (const auto & e : one.experts) all.insert(all.end(), e.begin(), e.end());
            w.add_tensor(p + "ffn_up_exps.weight", GGML_FNT2G768, {uint64_t(kLatent), uint64_t(kFf), uint64_t(kExperts)}, all);
            add_rate_groups(w, p + "ffn_down_exps.weight", kFf, kLatent, down.types, down.map, down.experts);
        });
        rate_groups_as_slots(g);
        check_side(g.tensors.at(un), one, kFf, kLatent, GGML_FNT_SLOTS768);
        check_plan(g, one, down);
    }
    // a map that gives an expert to the wrong group: the counts no longer match
    CHECK(threw([&] {
        (void)file([&](GgufWriter & w, const std::string & p) {
            both(w, p);
            for (auto & t : w.tensors) if (t.name == un + ".group") t.bytes[0] = 0;
        });
    }));
    // two group sizes in one stack: a bank holds slots of one
    CHECK(threw([&] {
        const Side mixed = side(rng, {GGML_FNT4G512, GGML_FNT2G768}, {0, 1, 0, 1, 0, 1});
        GgufFile g = file([&](GgufWriter & w, const std::string & p) {
            add_rate_groups(w, p + "ffn_up_exps.weight", kLatent * 2, kFf / 2, mixed.types, mixed.map, mixed.experts);
            add_rate_groups(w, p + "ffn_down_exps.weight", kFf, kLatent, down.types, down.map, down.experts);
        });
        rate_groups_as_slots(g);
    }));
    std::filesystem::remove(path);
}
}  // namespace nemochonk_test
