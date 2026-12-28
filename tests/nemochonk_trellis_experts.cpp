// NemoChonk with trellis-coded experts (FNT with groups of 512 and 768, one rate or rate groups, TQT, TQT3) against the same weights stored as F32, a partial
// bank against a full one, and the expert input capture. Part of test-nemochonk-cuda-parity (CUDA only).
#include "nemochonk_mini_model.hpp"

#include "dequant.hpp"
#include "moe_dump.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_plan.hpp"
#include "rate_group_slots.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace nemochonk_test {
namespace {
using namespace tqllm;

struct Trellis { uint32_t type; int group; size_t bytes; };  // file bytes per group of weights

std::vector<char> random_groups(Rng & rng, const Trellis & t, size_t weights) {
    const size_t groups = weights / size_t(t.group);
    std::vector<char> out(groups * t.bytes);
    for (size_t g = 0; g < groups; ++g) {
        const uint16_t scale = float_to_half(0.05f + 0.05f * std::fabs(rng.uniform(1.0f)));
        std::memcpy(out.data() + g * t.bytes, &scale, 2);
        for (size_t i = 2; i < t.bytes; ++i) out[g * t.bytes + i] = char(rng.next_u32() & 255u);
    }
    return out;
}

// The weights in the model's own basis: dequantize_host decodes TQT and TQT3 in TQ4's rotated basis, FNT in the plain one.
std::vector<char> plain_f32(const Trellis & t, const std::vector<char> & raw) {
    std::vector<float> w(raw.size() / t.bytes * size_t(t.group));
    dequantize_host(t.type, raw.data(), w.data(), int64_t(w.size()));
    if (t.group == 128) {
        static constexpr uint32_t signs[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
        for (size_t b = 0; b < w.size(); b += 128) {
            float * v = w.data() + b;
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; ++i)
                    if (!(i & h)) { const float x = v[i], y = v[i + h]; v[i] = x + y; v[i + h] = x - y; }
            for (int i = 0; i < 128; ++i) v[i] *= ((signs[i / 32] >> (i % 32)) & 1u ? -1.0f : 1.0f) / std::sqrt(128.0f);
        }
    }
    return to_f32_bytes(w);
}

GgufWriter model(const Trellis & up, const Trellis & down, int latent, int ff, int context, bool as_f32,
               uint64_t seed = 0x0f1e2d3c4b5a6978ull) {
    GgufWriter g = mini_nemochonk(latent, ff, context, [&](GgufWriter & gw, Rng &, const std::string & prefix) {
        Rng own{seed};
        const size_t weights = size_t(latent) * size_t(ff) * size_t(MiniDims::n_exp);
        const auto u = random_groups(own, up, weights), d = random_groups(own, down, weights);
        const uint64_t l = uint64_t(latent), f = uint64_t(ff), e = uint64_t(MiniDims::n_exp);
        gw.add_tensor(prefix + "ffn_up_exps.weight", as_f32 ? uint32_t(GGML_F32) : up.type, {l, f, e}, as_f32 ? plain_f32(up, u) : u);
        gw.add_tensor(prefix + "ffn_down_exps.weight", as_f32 ? uint32_t(GGML_F32) : down.type, {f, l, e}, as_f32 ? plain_f32(down, d) : d);
    });
    g.kv_str("tqllm.fnt.code", "fnt-c2w16-v1");
    g.kv_str("tqllm.tqt.code", "tqt-c2-v1");
    g.kv_str("tqllm.tqt3.code", "tqt3-c1-v1");
    return g;
}

std::vector<uint32_t> prompt_ids(size_t n) {
    std::vector<uint32_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = uint32_t(3 + (i * 7 + i / 9) % size_t(MiniDims::V - 3));
    return p;
}

// Prefill of all but the last six tokens, then those six one at a time: their logits.
std::vector<float> logits_of(Engine & eng, const std::vector<uint32_t> & p) {
    constexpr size_t steps = 6, V = size_t(MiniDims::V);
    std::vector<float> out(steps * V);
    CHECK(eng.prefill_state({p.begin(), p.end() - ptrdiff_t(steps)}, 0));
    for (size_t i = 0; i < steps; ++i) {
        const size_t pos = p.size() - steps + i;
        (void)eng.step(p[pos], uint32_t(pos), true, nullptr);
        eng.synchronize();
        CHECK(cudaMemcpy(out.data() + i * V, eng.logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    return out;
}

// |a - b| / |b| over all logits
double relative_error(const std::vector<float> & a, const std::vector<float> & b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        d += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        m += double(b[i]) * b[i];
    }
    return std::sqrt(d / m);
}

std::vector<char> file_bytes(const std::filesystem::path & p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

void check_model(const std::filesystem::path & dir, const char * label, const Trellis & up, const Trellis & down, int latent, int ff) {
    constexpr int context = 1200, block = MiniDims::moe_block, n_exp = MiniDims::n_exp, k = MiniDims::k_used;
    const auto coded = dir / "nemochonk_trellis.gguf", floats = dir / "nemochonk_trellis_f32.gguf";
    model(up, down, latent, ff, context, false).write(coded);
    model(up, down, latent, ff, context, true).write(floats);
    const GgufFile gc = gguf_open(coded.string()), gf = gguf_open(floats.string());
    const NemoChonkConfig cc = nemochonk_parse_config(gc), cf = nemochonk_parse_config(gf);
    const size_t slot = nemochonk_plan_vram(gc, cc, context).max_expert_slot_bytes;
    auto engine = [&](const GgufFile & g, const NemoChonkConfig & c, size_t budget) {
        return make_nemochonk_engine(g, c, context, {0, uint32_t(c.n_layer)}, {}, budget, size_t(64) << 20, nullptr, 0,
                                     /*enable_mtp=*/false, /*prompt_cache=*/false);
    };
    const std::vector<uint32_t> small = prompt_ids(150), large = prompt_ids(1100);  // one chunk; more than one chunk
    std::vector<float> ref_small, ref_large;
    {
        auto eng = engine(gf, cf, size_t(64) << 20);
        ref_small = logits_of(*eng, small);
        ref_large = logits_of(*eng, large);
    }
    std::vector<float> full_small, full_large;
    {
        auto eng = engine(gc, cc, size_t(64) << 20);
        CHECK(nemochonk_bank_capacity(*eng, block) == n_exp);
        full_small = logits_of(*eng, small);
        full_large = logits_of(*eng, large);
    }
    const double e_small = relative_error(full_small, ref_small), e_large = relative_error(full_large, ref_large);
    std::fprintf(stderr, "nemochonk trellis experts [%s]: against F32 %.5f (150 tokens) %.5f (1100 tokens)\n", label, e_small, e_large);
    CHECK(e_small < 1e-2 && e_large < 1e-2);
    {
        // the check above can fail: other expert weights in the same model move the logits far more
        const auto other = dir / "nemochonk_trellis_other.gguf";
        model(up, down, latent, ff, context, true, 0x1234567890abcdefull).write(other);
        const GgufFile go = gguf_open(other.string());
        auto eng = engine(go, cf, size_t(64) << 20);
        const double e_other = relative_error(logits_of(*eng, small), ref_small);
        std::fprintf(stderr, "nemochonk trellis experts [%s]: other experts %.5f\n", label, e_other);
        CHECK(e_other > 5e-2);
    }

    auto eng = engine(gc, cc, slot * 3);
    const int cap = nemochonk_bank_capacity(*eng, block);
    CHECK(cap >= k && cap < n_exp);
    const double p_small = relative_error(logits_of(*eng, small), full_small), p_large = relative_error(logits_of(*eng, large), full_large);
    std::fprintf(stderr, "nemochonk trellis experts [%s]: %d of %d slots against all %.7f %.7f\n", label, cap, n_exp, p_small, p_large);
    CHECK(p_small < 1e-4 && p_large < 1e-4);

    // Capture: one row per prompt token in order, whatever the bank holds, and the results unchanged.
    std::vector<char> rows[2];
    for (int partial = 0; partial < 2; ++partial) {
        const auto out = dir / ("capture" + std::to_string(partial));
        std::filesystem::remove_all(out);
        std::filesystem::create_directories(out);
        MoeDump dump(MoeDumpSpec{block, block, out.string()});
        std::unique_ptr<Engine> own;
        if (!partial) own = engine(gc, cc, size_t(64) << 20);
        Engine & e = partial ? *eng : *own;
        auto & nc = static_cast<NemoChonkCuda &>(e);
        MoeDump * const prev_dump = nc.moe_dump;
        nc.moe_dump = &dump;
        const auto got = logits_of(e, large);
        nc.moe_dump = prev_dump;
        CHECK(relative_error(got, full_large) < 1e-4);
        rows[partial] = file_bytes(out / ("L" + std::to_string(block) + ".x16"));
        CHECK(rows[partial].size() == large.size() * size_t(latent) * 2);
        const auto routes = file_bytes(out / ("L" + std::to_string(block) + ".rt"));
        size_t at = 0, tokens = 0;
        while (at < routes.size()) {
            int32_t n = 0;
            std::memcpy(&n, routes.data() + at, 4);
            CHECK(n > 0 && at + 4 + size_t(n) * size_t(2 * k + 1) * 4 <= routes.size());
            for (size_t i = 0; i < size_t(n) * size_t(k); ++i) {
                int32_t id = 0;
                float weight = 0;
                std::memcpy(&id, routes.data() + at + 4 + i * 4, 4);
                std::memcpy(&weight, routes.data() + at + 4 + (size_t(n) * size_t(k) + i) * 4, 4);
                CHECK(id >= 0 && id < n_exp && weight > 0 && weight <= cc.routed_scale * 1.001f);
            }
            at += 4 + size_t(n) * size_t(2 * k + 1) * 4;
            tokens += size_t(n);
        }
        CHECK(at == routes.size() && tokens == large.size());
    }
    double d = 0, m = 0;
    for (size_t i = 0; i < rows[0].size(); i += 2) {
        uint16_t a = 0, b = 0;
        std::memcpy(&a, rows[0].data() + i, 2);
        std::memcpy(&b, rows[1].data() + i, 2);
        d += std::pow(double(half_to_float(a)) - half_to_float(b), 2);
        m += std::pow(double(half_to_float(a)), 2);
    }
    CHECK(m > 0 && std::sqrt(d / m) < 1e-3);
}
// Up at 5 / 3 / 2 bits (groups of 768) and down at 6 / 4 / 2 (groups of 512), each with its own map, against the same weights as
// F32: with every expert on the card, with a part of them, and with the rest in RAM.
void check_rate_groups(const std::filesystem::path & dir) {
    constexpr int context = 1200, block = MiniDims::moe_block, n_exp = MiniDims::n_exp, latent = 768, ff = 512;
    const std::vector<uint32_t> ut{GGML_FNT5G768, GGML_FNT3G768, GGML_FNT2G768}, dt{GGML_FNT6G512, GGML_FNT4G512, GGML_FNT2G512};
    const std::vector<char> um{2, 0, 1, 2, 1, 2}, dm{1, 2, 2, 0, 1, 2};
    const auto path = [&](bool as_f32) { return dir / (as_f32 ? "nemochonk_groups_f32.gguf" : "nemochonk_groups.gguf"); };
    for (const bool as_f32 : {false, true}) {
        GgufWriter g = mini_nemochonk(latent, ff, context, [&](GgufWriter & gw, Rng &, const std::string & prefix) {
            Rng own{0x7c15f39cc0605cedull};
            const auto side = [&](const std::string & name, uint64_t cols, uint64_t rows, const std::vector<uint32_t> & types, const std::vector<char> & map) {
                std::vector<std::vector<char>> experts;
                std::vector<char> all;
                for (const char m : map) {
                    const uint32_t type = types[size_t(m)];
                    const int group = gguf_fnt_group(type);
                    const Trellis t{type, group, 2 + size_t(group / 16) * size_t(gguf_fnt_kb(type))};
                    experts.push_back(random_groups(own, t, size_t(cols * rows)));
                    const auto f = plain_f32(t, experts.back());
                    all.insert(all.end(), f.begin(), f.end());
                }
                if (as_f32) gw.add_tensor(name, GGML_F32, {cols, rows, uint64_t(n_exp)}, all);
                else add_rate_groups(gw, name, cols, rows, types, map, experts);
            };
            side(prefix + "ffn_up_exps.weight", latent, ff, ut, um);
            side(prefix + "ffn_down_exps.weight", ff, latent, dt, dm);
        });
        g.kv_str("tqllm.fnt.code", "fnt-c2w16-v1");
        g.write(path(as_f32));
    }
    GgufFile gc = gguf_open(path(false).string());
    const GgufFile gf = gguf_open(path(true).string());
    rate_groups_as_slots(gc);
    const NemoChonkConfig cc = nemochonk_parse_config(gc), cf = nemochonk_parse_config(gf);
    nemochonk_validate_schema(gc, cc);
    const auto vram = nemochonk_plan_vram(gc, cc, context);
    auto engine = [&](const GgufFile & g, const NemoChonkConfig & c, size_t budget) {
        return make_nemochonk_engine(g, c, context, {0, uint32_t(c.n_layer)}, {}, budget, size_t(64) << 20, nullptr, 0,
                                     /*enable_mtp=*/false, /*prompt_cache=*/false);
    };
    const std::vector<uint32_t> small = prompt_ids(150), large = prompt_ids(1100);
    auto reference = engine(gf, cf, size_t(64) << 20);
    const auto ref_small = logits_of(*reference, small), ref_large = logits_of(*reference, large);
    reference.reset();
    auto full = engine(gc, cc, size_t(64) << 20);
    CHECK(nemochonk_bank_capacity(*full, block) == n_exp);
    const auto full_small = logits_of(*full, small), full_large = logits_of(*full, large);
    full.reset();
    const double e_small = relative_error(full_small, ref_small), e_large = relative_error(full_large, ref_large);
    std::fprintf(stderr, "nemochonk rate groups: against F32 %.5f (150 tokens) %.5f (1100 tokens)\n", e_small, e_large);
    CHECK(e_small < 1e-2 && e_large < 1e-2);
    {
        auto part = engine(gc, cc, size_t(vram.max_expert_slot_bytes) * 3);
        const int cap = nemochonk_bank_capacity(*part, block);
        CHECK(cap >= MiniDims::k_used && cap < n_exp);
        const double p_small = relative_error(logits_of(*part, small), full_small), p_large = relative_error(logits_of(*part, large), full_large);
        std::fprintf(stderr, "nemochonk rate groups: %d of %d slots against all %.7f %.7f\n", cap, n_exp, p_small, p_large);
        CHECK(p_small < 1e-4 && p_large < 1e-4);
    }
}

struct ScopedHostTierEnv {
    bool had = false;
    std::string prev;
    explicit ScopedHostTierEnv(const char * val) {
        if (const char * old = std::getenv("TQLLM_HOST_TIER")) {
            had = true;
            prev = old;
        }
        setenv("TQLLM_HOST_TIER", val, 1);
    }
    ~ScopedHostTierEnv() {
        if (had) setenv("TQLLM_HOST_TIER", prev.c_str(), 1);
        else unsetenv("TQLLM_HOST_TIER");
    }
    ScopedHostTierEnv(const ScopedHostTierEnv &) = delete;
    ScopedHostTierEnv & operator=(const ScopedHostTierEnv &) = delete;
};

// RAM-tier parity on a fixture meeting the >= 1 MiB slot and >= 64 block minima:
// disk case explicitly forces HostTier off (otherwise prefill_state() auto-fits), RAM case asserts HostTier placement.
void check_rate_groups_ram_parity(const std::filesystem::path & dir) {
    constexpr int context = 1200, block = MiniDims::moe_block, n_exp = 72, latent = 768, ff = 2048;
    const std::vector<uint32_t> ut{GGML_FNT5G768, GGML_FNT3G768, GGML_FNT2G768}, dt{GGML_FNT6G512, GGML_FNT4G512, GGML_FNT2G512};
    std::vector<char> um(static_cast<size_t>(n_exp)), dm(static_cast<size_t>(n_exp));
    for (int i = 0; i < n_exp; ++i) {
        um[size_t(i)] = char((i * 5 + 2) % 3);
        dm[size_t(i)] = char((i * 7 + 1) % 3);
    }
    const auto path = dir / "nemochonk_groups_ram.gguf";
    {
        GgufWriter g = mini_nemochonk(latent, ff, context, [&](GgufWriter & gw, Rng &, const std::string & prefix) {
            Rng own{0x7c15f39cc0605cedull};
            const auto side = [&](const std::string & name, uint64_t cols, uint64_t rows,
                                  const std::vector<uint32_t> & types, const std::vector<char> & map) {
                std::vector<std::vector<char>> experts;
                for (const char m : map) {
                    const uint32_t type = types[size_t(m)];
                    const int group = gguf_fnt_group(type);
                    const Trellis t{type, group, 2 + size_t(group / 16) * size_t(gguf_fnt_kb(type))};
                    experts.push_back(random_groups(own, t, size_t(cols * rows)));
                }
                add_rate_groups(gw, name, cols, rows, types, map, experts);
            };
            side(prefix + "ffn_up_exps.weight", latent, ff, ut, um);
            side(prefix + "ffn_down_exps.weight", ff, latent, dt, dm);
        }, n_exp, block);
        g.kv_str("tqllm.fnt.code", "fnt-c2w16-v1");
        g.write(path);
    }
    GgufFile gc = gguf_open(path.string());
    rate_groups_as_slots(gc);
    const NemoChonkConfig cc = nemochonk_parse_config(gc);
    nemochonk_validate_schema(gc, cc);
    const auto vram = nemochonk_plan_vram(gc, cc, context);
    CHECK(vram.max_expert_slot_bytes >= (size_t(1) << 20));
    auto engine = [&](size_t budget) {
        return make_nemochonk_engine(gc, cc, context, {0, uint32_t(cc.n_layer)}, {}, budget, size_t(64) << 20, nullptr, 0,
                                     /*enable_mtp=*/false, /*prompt_cache=*/false);
    };
    const std::vector<uint32_t> small = prompt_ids(150), large = prompt_ids(1100);
    auto full = engine(size_t(256) << 20);
    CHECK(nemochonk_bank_capacity(*full, block) == n_exp);
    const auto full_small = logits_of(*full, small), full_large = logits_of(*full, large);
    full.reset();

    int dev = 0, integrated = 0, coherent = 0;
    const bool ram_eligible =
        !is_wsl() &&
        cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess &&
        !integrated &&
        (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess || !coherent);
    for (const bool ram : {false, true}) {
        if (ram && !ram_eligible) continue;
        ScopedHostTierEnv env_guard(ram ? "auto" : "off");
        auto part = engine(size_t(vram.max_expert_slot_bytes) * 3);
        const int cap = nemochonk_bank_capacity(*part, block);
        CHECK(cap >= MiniDims::k_used && cap < n_exp);
        auto & nc = static_cast<NemoChonkCuda &>(*part);
        if (ram) {
            nemochonk_fit_host_tier(*part);
            CHECK(nc.host_tier != nullptr && nc.host_tier->attached_chunks() > 0);
            CHECK(nc.host_tier_enabled_in_bank && nc.bank->host_tier() != nullptr);
        } else {
            CHECK(nc.host_tier == nullptr && !nc.host_tier_enabled_in_bank && nc.bank->host_tier() == nullptr);
        }
        const double p_small = relative_error(logits_of(*part, small), full_small);
        const double p_large = relative_error(logits_of(*part, large), full_large);
        if (!ram) CHECK(nc.bank->host_tier() == nullptr && !nc.host_tier_enabled_in_bank);
        else CHECK(nc.bank->host_tier() != nullptr && nc.host_tier_enabled_in_bank);
        std::fprintf(stderr, "nemochonk rate groups RAM parity: %d of %d slots%s against all %.7f %.7f\n",
                     cap, n_exp, ram ? ", HostTier attached" : ", disk (HostTier off)", p_small, p_large);
        CHECK(p_small < 1e-4 && p_large < 1e-4);
    }
}

// Final-layer MoE capture under prefill_state() (sampling and MTP ingestion false) with a partial bank.
void check_final_layer_capture(const std::filesystem::path & dir) {
    constexpr int context = 1200, final_block = 3, n_exp = MiniDims::n_exp, k = MiniDims::k_used, latent = 512, ff = 512;
    const Trellis fnt4{GGML_FNT4G512, 512, 2 + 32 * 4};
    const auto coded = dir / "nemochonk_final_moe.gguf";
    {
        GgufWriter g = mini_nemochonk(latent, ff, context, [&](GgufWriter & gw, Rng &, const std::string & prefix) {
            Rng own{0x0f1e2d3c4b5a6978ull};
            const size_t weights = size_t(latent) * size_t(ff) * size_t(n_exp);
            const auto u = random_groups(own, fnt4, weights), d = random_groups(own, fnt4, weights);
            const uint64_t l = uint64_t(latent), f = uint64_t(ff), e = uint64_t(n_exp);
            gw.add_tensor(prefix + "ffn_up_exps.weight", fnt4.type, {l, f, e}, u);
            gw.add_tensor(prefix + "ffn_down_exps.weight", fnt4.type, {f, l, e}, d);
        }, n_exp, final_block);
        g.kv_str("tqllm.fnt.code", "fnt-c2w16-v1");
        g.write(coded);
    }
    const GgufFile gc = gguf_open(coded.string());
    const NemoChonkConfig cc = nemochonk_parse_config(gc);
    const size_t slot = nemochonk_plan_vram(gc, cc, context).max_expert_slot_bytes;
    auto engine = [&](size_t budget) {
        return make_nemochonk_engine(gc, cc, context, {0, uint32_t(cc.n_layer)}, {}, budget, size_t(64) << 20, nullptr, 0,
                                     /*enable_mtp=*/false, /*prompt_cache=*/false);
    };
    const std::vector<uint32_t> large = prompt_ids(1100);
    auto full = engine(size_t(64) << 20);
    CHECK(nemochonk_bank_capacity(*full, final_block) == n_exp);
    const auto full_large = logits_of(*full, large);
    full.reset();

    auto part = engine(slot * 3);
    const int cap = nemochonk_bank_capacity(*part, final_block);
    CHECK(cap >= k && cap < n_exp);
    const auto out = dir / "capture_final_moe";
    std::filesystem::remove_all(out);
    std::filesystem::create_directories(out);
    MoeDump dump(MoeDumpSpec{final_block, final_block, out.string()});
    auto & nc = static_cast<NemoChonkCuda &>(*part);
    MoeDump * const prev_dump = nc.moe_dump;
    nc.moe_dump = &dump;
    const auto got = logits_of(*part, large);
    nc.moe_dump = prev_dump;
    CHECK(relative_error(got, full_large) < 1e-4);

    const auto rows = file_bytes(out / ("L" + std::to_string(final_block) + ".x16"));
    CHECK(rows.size() == large.size() * size_t(latent) * 2);
    const auto routes = file_bytes(out / ("L" + std::to_string(final_block) + ".rt"));
    size_t at = 0, tokens = 0;
    while (at < routes.size()) {
        int32_t n = 0;
        std::memcpy(&n, routes.data() + at, 4);
        CHECK(n > 0 && at + 4 + size_t(n) * size_t(2 * k + 1) * 4 <= routes.size());
        at += 4 + size_t(n) * size_t(2 * k + 1) * 4;
        tokens += size_t(n);
    }
    CHECK(at == routes.size() && tokens == large.size());
}
}  // namespace

void run_nemochonk_trellis_expert_tests(const std::filesystem::path & dir) {
    const Trellis tqt{GGML_TQT, 128, 66}, tqt3{GGML_TQT3, 128, 50};
    check_rate_groups(dir);
    check_rate_groups_ram_parity(dir);
    check_final_layer_capture(dir);
    auto fnt = [](uint32_t bits) { return Trellis{bits == 8 ? uint32_t(GGML_FNT8G512) : GGML_FNT4G512 + bits - 4, 512, 2 + 32 * size_t(bits)}; };
    for (uint32_t bits = 4; bits <= 8; ++bits)
        check_model(dir, ("FNT" + std::to_string(bits)).c_str(), fnt(bits), fnt(bits), 512, 512);
    auto fnt768 = [](uint32_t bits) { return Trellis{GGML_FNT2G768 + bits - 2, 768, 2 + 48 * size_t(bits)}; };
    for (uint32_t bits = 2; bits <= 5; ++bits)  // the shape of the 95B's experts: 768 columns up, a multiple of 512 down
        check_model(dir, ("FNT" + std::to_string(bits) + "/768 up").c_str(), fnt768(bits),
                    bits < 4 ? Trellis{bits == 2 ? uint32_t(GGML_FNT2G512) : uint32_t(GGML_FNT3G512), 512, 2 + 32 * size_t(bits)} : fnt(bits), 768, 512);
    check_model(dir, "TQT", tqt, tqt, 128, 256);
    check_model(dir, "TQT3", tqt3, tqt3, 128, 256);
    check_model(dir, "TQT3 up, FNT5 down", tqt3, fnt(5), 768, 512);  // a latent width that is no multiple of 512
}

}  // namespace nemochonk_test
