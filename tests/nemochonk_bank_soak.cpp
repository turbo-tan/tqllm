// Repeats the EXL3 bank placements of NemoChonk on a small model and compares every turn with a full bank whose decode
// graphs are off. A fault or hang that needs many turns shows here; one part of the engine can be left out per run, to
// see which one a fault needs. Not a ctest: started by hand or by a soak script, with its own time limit.
//   test-nemochonk-bank-soak <partial|full|disk> <turns> [no-cpu-lane] [no-copy-back] [no-graphs]
// More switches need no code here: CUDA_LAUNCH_BLOCKING=1 names the kernel that faults, TQLLM_DEBUG=nc_place_trace waits
// for the shortcut router before the mixer is queued.
#include "nemochonk_test_util.hpp"

#include "device_cap.h"
#include "gguf.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_cuda_impl.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace tqllm;
using namespace nemochonk_test;
namespace fs = std::filesystem;

namespace {

constexpr int kExperts = 40;

size_t expert_slot_bytes(const GgufFile & g, const std::string & blk) {
    size_t b = 0;
    for (const char * n : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) b += size_t(g.tensors.at(blk + n).bytes) / kExperts;
    return b;
}

// The host-tier model of the parity test: 512 x 1536 experts at 3 bpw, MXFP4 draft layer.
GgufFile build_model(const fs::path & dir) {
    constexpr int nh = 2, L = 512, Fe = 1536;
    Exl3HfBuilder xb;
    xb.max_pos = 512;
    xb.write_config(dir, "M*E", 256, L, Fe, kExperts, nh);
    SafeWriter sw;
    xb.add_globals(sw);
    xb.add_gdp(sw, 0);
    xb.add_dsa_moe(sw, 1, nh, L, Fe, kExperts);
    sw.write(dir / "model.safetensors");
    const fs::path mtp = dir / "soak-MTP.gguf";
    xb.write_mtp_sidecar(mtp, 2, xb.D, nh, L, Fe, kExperts);
    GgufFile g = gguf_open(dir.string());
    nemochonk_overlay_mtp_gguf(g, mtp.string());
    return g;
}

std::vector<uint32_t> turn(Engine & e, int t) {
    std::vector<uint32_t> prompt(size_t(12 + (t * 7) % 85));  // below and above the CPU lane's and the GEMM's limits
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t(3 + (i * size_t(5 + 2 * (t % 9)) + size_t(t)) % 125);
    e.spec_begin(prompt, 32, 1 + t % 7);
    while (e.spec_advance()) {}
    return e.spec_finish(nullptr);
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string place = argc > 1 ? argv[1] : "";
    const int turns = argc > 2 ? std::atoi(argv[2]) : 0;
    std::set<std::string> off;
    for (int i = 3; i < argc; ++i) off.insert(argv[i]);
    for (const auto & o : off)
        if (o != "no-cpu-lane" && o != "no-copy-back" && o != "no-graphs") { std::fprintf(stderr, "unknown switch %s\n", o.c_str()); return 2; }
    if ((place != "partial" && place != "full" && place != "disk") || turns <= 0) {
        std::fprintf(stderr, "usage: %s <partial|full|disk> <turns> [no-cpu-lane] [no-copy-back] [no-graphs]\n", argv[0]);
        return 2;
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) return 77;
    tqllm::skip_test_without_mma("nemochonk-bank-soak");

    const fs::path dir = fs::temp_directory_path() / ("tqllm_nemochonk_bank_soak_" + std::to_string(os::process_id()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        const GgufFile g = build_model(dir);
        const NemoChonkConfig cfg = nemochonk_parse_config(g);
        nemochonk_validate_schema(g, cfg);
        const size_t full_b = size_t(128) << 20, part_b = (expert_slot_bytes(g, "blk.1.") + expert_slot_bytes(g, "blk.2.")) * 6u;
        auto open = [&](size_t bank_b, bool host_tier) {
            if (!host_tier) setenv("TQLLM_HOST_TIER", "off", 1);
            auto e = make_nemochonk_engine(g, cfg, 256, {0, uint32_t(cfg.n_layer)}, {}, bank_b, size_t(64) << 20, nullptr, 0,
                                           /*enable_mtp=*/true);
            if (!host_tier) unsetenv("TQLLM_HOST_TIER");
            e->set_ignore_eos(true);
            if (host_tier) nemochonk_calibrate_cpu_lane(*e);
            nemochonk_fit_host_tier(*e);
            nemochonk_preload_banks(*e);
            return e;
        };
        auto ref = open(full_b, true);
        dynamic_cast<NemoChonkCuda &>(*ref).set_decode_graphs_disabled(true);
        auto eng = open(place == "full" ? full_b : part_b, place != "disk");
        auto & nc = dynamic_cast<NemoChonkCuda &>(*eng);
        if (off.count("no-graphs")) nc.set_decode_graphs_disabled(true);
        if (off.count("no-cpu-lane")) for (auto & el : nc.moe_cpu_eligible) el = 0;
        const bool had_copy_back = nc.host_tier_copy_back;
        if (off.count("no-copy-back") && nc.host_tier_enabled_in_bank) {
            nc.bank->set_host_tier(nc.host_tier.get(), /*prefetch=*/false, /*copy_back=*/false, nc.host_tier_scan_bypass);
            nc.host_tier_copy_back = false;
        }
        std::fprintf(stderr, "bank-soak: %s, slots %d and %d of %d, host tier %d, CPU lane %d, copy-back %d (as fitted %d)\n",
                     place.c_str(), nc.bank->slots(0), nc.bank->slots(1), kExperts, int(nc.host_tier_enabled_in_bank),
                     int(nc.cpu_lane_active(0)), int(nc.host_tier_copy_back), int(had_copy_back));
        for (int t = 0; t < turns; ++t) {
            const auto want = turn(*ref, t);
            const auto got = turn(*eng, t);
            CHECK(want.size() == 32u);
            if (got != want) {
                size_t i = 0;
                while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
                std::fprintf(stderr, "bank-soak: turn %d differs from the full bank at token %zu\n", t, i);
                return 1;
            }
            if (t % 10 == 9) std::fprintf(stderr, "bank-soak: %d turns\n", t + 1);
        }
        const auto gs = nemochonk_decode_graph_stats(*eng);
        std::fprintf(stderr, "bank-soak: PASS (graph captures %llu, replays %llu)\n", (unsigned long long) gs.captures,
                     (unsigned long long) gs.replays);
    }
    fs::remove_all(dir);
    return 0;
}
