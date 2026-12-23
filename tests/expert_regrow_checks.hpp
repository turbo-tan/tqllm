#pragma once
#include "bank_owner.hpp"

// Regrow checks for --np > 1 uniform, full-resident, small host tier, tight budget, lent/temporary, and refill-queue banks,
// run by tests/mixed_expert_cache.cu (uses its require() and check()).
template <class Source>
static void run_expert_regrow_checks(const Source & source, int layers, int experts, int slots, int hidden, int ff, size_t budget) {
    {   // regrow after shrink_to_free without layer_target (--np > 1 with set_layer_slots): needs_regrow and regrow restore banks
        auto same = [&](int, int id) { return source(1, id); };
        MixedExpertCache np(layers, experts, hidden, ff, 1, 2 * budget, same, nullptr);
        np.set_layer_slots(std::vector<int>(size_t(layers), slots));
        for (int l = 0; l < layers; ++l) { np.prepare(l, {0, 1, 2}); np.wait_misses(); }
        require(!np.needs_regrow(), "uniform np > 1 cache starts at target");
        const size_t per = np.bank_bytes(0) / size_t(slots);
        require(np.shrink_to_free(size_t(layers) * per * 2, 1) == layers && np.needs_regrow(), "shrink without layer_target sets needs_regrow");
        const int grown = np.regrow(0);
        require(grown == layers && !np.needs_regrow(), "regrow without layer_target restores all layers");
        for (int l = 0; l < layers; ++l) require(np.slots(l) == slots, "every layer back at capacity after regrow");
        std::puts("regrow after shrink_to_free (--np > 1 uniform): PASS");
    }
    {   // full-resident regrow restores full_bank() (missing experts refilled when target >= experts)
        MixedExpertCache full(layers, 4, hidden, ff, 1, 2 * budget, [&](int, int id) { return source(1, id); }, nullptr);
        full.set_layer_slots(std::vector<int>(size_t(layers), 4));
        std::vector<int> slot_of;
        for (int l = 0; l < layers; ++l) { full.prepare(l, {0, 1, 2, 3}); full.wait_misses(); require(full.full_bank(l, slot_of), "setup full_bank"); }
        require(full.shrink_to_free(size_t(layers) * (full.bank_bytes(0) / 4), 1) == layers && full.regrow(0) == layers && !full.needs_regrow(), "regrow full-resident capacity");
        for (int l = 0; l < layers; ++l) require(full.full_bank(l, slot_of), "regrow refills missing experts");
        std::puts("regrow refills missing experts for full-resident banks: PASS");
    }
    {   // set_background_fill: the slots come back at once, the experts the shrink dropped do not (the engine loads them later)
        MixedExpertCache bg(layers, 4, hidden, ff, 1, 2 * budget, [&](int, int id) { return source(1, id); }, nullptr);
        bg.set_layer_slots(std::vector<int>(size_t(layers), 4));
        std::vector<int> slot_of;
        for (int l = 0; l < layers; ++l) { bg.prepare(l, {0, 1, 2, 3}); bg.wait_misses(); }
        bg.set_background_fill(true);
        require(bg.shrink_to_free(size_t(layers) * (bg.bank_bytes(0) / 4), 1) == layers && bg.needs_regrow(), "background fill: a shrunk bank still regrows");
        const auto misses = bg.stats().misses;
        require(bg.regrow(0) == layers && !bg.needs_regrow(), "background fill: slots are back, nothing left for regrow");
        require(bg.stats().misses == misses, "background fill: regrow loaded no expert from the host");
        for (int l = 0; l < layers; ++l) require(bg.slots(l) == 4 && !bg.full_bank(l, slot_of), "background fill: the dropped expert is still missing");
        std::puts("regrow with background fill returns slots without loading experts: PASS");
    }
    {   // small host tier (active blocks < experts): chunked prepare in regrow succeeds without throwing "tier too small"
        auto same = [&](int, int id) { return source(1, id); };
        std::vector<std::vector<char>> packed_blocks(4);
        size_t block_b = 0;
        {
            std::vector<void *> dev_tmp;
            cudaStream_t ls = nullptr;
            check(cudaStreamCreateWithFlags(&ls, cudaStreamNonBlocking));
            auto up = [&](const void * data, size_t bytes) -> const void * {
                void * p = nullptr;
                check(cudaMalloc(&p, bytes));
                if (data) check(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice));
                dev_tmp.push_back(p);
                return p;
            };
            for (int e = 0; e < 4; ++e) {
                const auto src = same(1, e);
                for (int p = 0; p < 3; ++p) {
                    if (!src[p].bytes.data && !src[p].bytes.size) continue;
                    const int cols = p == 2 ? ff : hidden, rows = p == 2 ? hidden : ff;
                    const auto * wf = weight_format(src[p].type);
                    const auto * rd = reinterpret_cast<const char *>(src[p].bytes.data);
                    Mat m = wf->load(std::vector<char>(rd, rd + src[p].bytes.size), rows, cols, up, ls);
                    check(cudaStreamSynchronize(ls));
                    const size_t sb = m.fmt->row_bytes(cols) * size_t(rows);
                    const size_t ab = m.fmt->aux_row_bytes(cols) * size_t(rows);
                    const size_t cur = packed_blocks[size_t(e)].size();
                    packed_blocks[size_t(e)].resize(cur + sb + ab);
                    check(cudaMemcpy(packed_blocks[size_t(e)].data() + cur, m.p, sb, cudaMemcpyDeviceToHost));
                    if (ab) check(cudaMemcpy(packed_blocks[size_t(e)].data() + cur + sb, m.aux, ab, cudaMemcpyDeviceToHost));
                }
                for (void * p : dev_tmp) cudaFree(p);
                dev_tmp.clear();
            }
            check(cudaStreamDestroy(ls));
            block_b = packed_blocks[0].size();
        }
        std::vector<size_t> lb(size_t(layers), block_b);
        char * tier_mem = nullptr;
        check(cudaMallocHost(reinterpret_cast<void **>(&tier_mem), block_b));
        HostExpertTier tiny(layers, 4, lb, tier_mem, block_b,
            [&](int, int e, char * dst) {
                std::memcpy(dst, packed_blocks[size_t(e)].data(), block_b);
            }, 1);
        cudaStream_t ms = nullptr;
        check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        MixedExpertCache tc(layers, 4, hidden, ff, 4, 2 * budget, same, nullptr);
        tc.set_miss_stream(ms);
        tc.set_host_tier(&tiny);
        tc.set_layer_slots(std::vector<int>(size_t(layers), 4));
        for (int l = 0; l < layers; ++l) { tc.prepare(l, {0}); tc.wait_misses(); }
        require(tc.needs_regrow(), "tiny tier setup leaves missing experts");
        require(tc.regrow(0) == layers && !tc.needs_regrow(), "regrow batches prepares for tiny host tier");
        std::vector<int> slot_of;
        for (int l = 0; l < layers; ++l) require(tc.full_bank(l, slot_of), "tiny tier full_bank after regrow");
        tc.set_host_tier(nullptr);
        tc.set_miss_stream(nullptr);
        check(cudaStreamDestroy(ms));
        check(cudaFreeHost(tier_mem));
        std::puts("regrow with small HostExpertTier (chunked prepare): PASS");
    }
    {   // budget smaller than all full banks settles (zero victim evictions), and oversized keep_free clears needs_regrow
        auto same = [&](int, int id) { return source(1, id); };
        MixedExpertCache probe(layers, 4, hidden, ff, 4, 2 * budget, same, nullptr);
        probe.set_layer_slots(std::vector<int>(size_t(layers), 4));
        probe.prepare(0, {0, 1, 2, 3}); probe.wait_misses();
        const size_t full_one = probe.bank_bytes(0);
        MixedExpertCache tight_full(layers, 4, hidden, ff, 4, full_one * 2 + full_one / 4, same, nullptr);
        tight_full.set_layer_slots(std::vector<int>(size_t(layers), 4));
        tight_full.prepare(0, {0, 1, 2, 3}); tight_full.wait_misses();
        tight_full.prepare(1, {0, 1, 2, 3}); tight_full.wait_misses();
        tight_full.prepare(2, {0, 1, 2, 3}); tight_full.wait_misses();  // evicts 1 full layer from budget
        const uint64_t drops_before = tight_full.stats().bank_drops;
        require(!tight_full.needs_regrow(), "missing full bank that exceeds budget does not trigger needs_regrow");
        require(tight_full.regrow(0) == 0 && tight_full.stats().bank_drops == drops_before,
                "regrow settles without evicting existing banks when budget holds fewer than all full banks");
        probe.release_bank(0);
        size_t fr = 0, tot = 0; check(cudaMemGetInfo(&fr, &tot));
        require(!probe.needs_regrow(fr + (size_t(1) << 20)), "needs_regrow(keep_free) respects free VRAM reserve");
        require(probe.regrow(fr + (size_t(1) << 20)) == 0, "regrow(keep_free) skips banks exceeding free VRAM");
        require(probe.needs_regrow(fr + (size_t(1) << 20), {}, full_one * 2 + (size_t(64) << 20)) && probe.needs_regrow(fr + (size_t(1) << 20), {}, SIZE_MAX),
                "memory the caller can release counts as free");
        require(!tight_full.needs_regrow(0, {}, SIZE_MAX), "releasable memory does not lift the cache budget");
        std::puts("regrow tight budget & keep_free settle without thrashing: PASS");
    }
    {   // temporary prefill banks, lent layers (BankOwner), and queued background refill banks are skipped cleanly
        auto same = [&](int, int id) { return source(1, id); };
        MixedExpertCache lc(layers, 4, hidden, ff, slots, 2 * budget, same, nullptr);
        lc.set_layer_slots(std::vector<int>(size_t(layers), 4));
        for (int l = 1; l < layers; ++l) { lc.prepare(l, {0, 1, 2, 3}); lc.wait_misses(); }
        lc.prepare(0, {0}, 1); lc.wait_misses();  // temporary prefill bank
        require(!lc.needs_regrow() && lc.regrow(0) == 0, "temporary bank ignored by needs_regrow and regrow");
        lc.release_bank(0);
        auto ops = bank_owner_ops(lc);
        ops.loan.refill = [&](int l, const std::vector<int> & ex) {
            lc.prepare(l, ex); lc.wait_misses();
            return BankReturn::Loaded;
        };
        ops.stale = [] {};
        BankOwner owner(std::move(ops));
        owner.add_lent(0, {0, 1, 2, 3});
        require(lc.shrink_to_free(lc.bank_bytes(1) / 2, 1) > 0, "lent setup shrink");
        require(lc.needs_regrow(0, owner.lent_layers()), "non-lent shrunk layer still regrows");
        require(owner.regrow(0) >= 1 && !lc.bank_ready(0), "BankOwner::regrow grows non-lent layer and skips lent layer 0");
        (void) owner.give_back();
        require(lc.bank_ready(0), "lent layer restored once by give_back");
        lc.release_bank(0);
        lc.prepare(0, {0, 1}); lc.wait_misses();
        lc.queue_refill(0, {2, 3});
        require(!lc.needs_regrow() && lc.regrow(0) == 0, "bank with queued background refill skipped by needs_regrow and regrow");
        require(!lc.resident(0, 2), "queued background refill not synchronously preloaded by regrow");
        std::puts("regrow skips temporary, lent, and background-refill banks: PASS");
    }
    {   // set_layer_tiers + shrink_to_free restores full layer_plan on regrow
        auto same = [&](int, int id) { return source(1, id); };
        MixedExpertCache tr(layers, experts, hidden, ff, slots, 2 * budget, same, nullptr);
        tr.set_layer_tiers(std::vector<int>(size_t(layers), 1), 0);
        for (int l = 0; l < layers; ++l) { tr.prepare(l, {0, 1, 2}); tr.wait_misses(); }
        require(tr.shrink_to_free(size_t(layers) * (tr.bank_bytes(0) / size_t(slots)), 1) == layers, "tiers shrink");
        require(tr.needs_regrow() && tr.regrow(0) == layers && !tr.needs_regrow(), "tiers regrow restores plan");
        for (int l = 0; l < layers; ++l) require(tr.slots(l) == slots, "tiers slot count restored");
        std::puts("regrow set_layer_tiers restore: PASS");
    }
}
