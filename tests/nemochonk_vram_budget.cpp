// --vram-budget while a conversation grows: the expert bank gives slots back for a longer K/V, and what still does not
// fit is refused as "out of memory" instead of going past the ceiling. Part of test-nemochonk-cuda-parity (CUDA only).
#include "nemochonk_test_util.hpp"

#include "device_free_cuda.hpp"
#include "nemochonk_cuda_impl.hpp"

#include <cstdio>
#include <memory>
#include <string>

namespace nemochonk_test {

void run_nemochonk_vram_budget_test(const tqllm::GgufFile & g, const tqllm::NemoChonkConfig & cfg) {
    using namespace tqllm;
    constexpr size_t MiB = size_t(1) << 20;
    auto eng = make_nemochonk_engine(g, cfg, 60000, {0, uint32_t(cfg.n_layer)}, {}, 64 * MiB, 64 * MiB, nullptr, 0, /*enable_mtp=*/false);
    auto & nc = static_cast<NemoChonkCuda &>(*eng);
    if (!nc.bank || !nc.dsa_kv.lazy()) { std::fprintf(stderr, "nemochonk: K/V does not grow on this GPU, budget test skipped\n"); return; }

    // The ceiling leaves `left`; the bank gives back what it is asked for as long as it `gives` (here: the ceiling rises).
    struct Restore { ~Restore() { vram_ceiling() = 0; } } restore;
    auto leave = [](size_t left) { vram_ceiling() = process_vram_bytes() + left; };
    size_t asked = 0;
    bool gives = true;
    BankOwnerOps ops = bank_owner_ops(*nc.bank);
    ops.shrink = [&](size_t bytes, int, bool) { asked += bytes; if (gives) vram_ceiling() += bytes; return gives ? 1 : 0; };
    ops.stale = [] {};
    nc.bank_owner = std::make_unique<BankOwner>(std::move(ops));
    auto mapped = [&] { return nc.dsa_kv.mapped_bytes() + nc.dsa_ik_kv.mapped_bytes(); };
    auto refused = [](auto && f) {
        try { f(); } catch (const std::exception & e) { return std::string(e.what()).find("out of memory") != std::string::npos; }
        return false;
    };

    const size_t at_start = mapped();
    leave(1 * MiB);
    nc.ensure_kv_mapped(20000);
    CHECK(asked > 0 && mapped() > at_start);

    const size_t grown = mapped();
    asked = 0;
    gives = false;
    vram_ceiling() = 1;  // whatever the allocator gives back meanwhile
    CHECK(refused([&] { nc.ensure_kv_mapped(50000); }));
    CHECK(asked > 0 && mapped() == grown);

    asked = 0;
    CHECK(refused([&] { nc.ensure_indexer_scores(1, 40000); }));
    CHECK(asked > 0);
    leave(0);
    gives = true;
    nc.ensure_indexer_scores(1, 40000);
    CHECK(nc.dsa_idx_scores_cap >= 40000);
    std::fprintf(stderr, "nemochonk: --vram-budget holds while the K/V grows: OK\n");
}

}  // namespace nemochonk_test
