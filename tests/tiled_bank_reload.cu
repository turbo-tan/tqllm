// A bank tiled in place (every expert resident, no pack in RAM) that a long prompt borrowed must be reloaded as tiles: the
// kernels read tiles from then on. Untiled reloads gave garbage answers on PCs with little RAM. Two sources: the model file,
// and a prepack in RAM (the MTP layer), which must be rewritten as tiles.
#include "packed_experts.hpp"
#include "quant_kernels.cuh"
#include "tq3_expert_cache.hpp"
#include "weight_format.hpp"
#include <cstdio>
#include <cstring>
#include <functional>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

using namespace tqllm;
static void check(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }

int main() try {
    constexpr int hidden = 512, ff = 256, experts = 8, layer = 0;
    const std::array<uint32_t, 3> types{19, 19, 16};  // IQ1_S, IQ1_S, IQ2_XXS: formats with tiles
    std::vector<std::array<std::vector<char>, 3>> raw(experts);
    std::mt19937 rng(665);
    for (auto & e : raw) for (int p = 0; p < 3; ++p) {
        uint64_t block, bytes;
        if (!gguf_block_layout(types[size_t(p)], block, bytes)) throw std::runtime_error("missing block layout");
        e[size_t(p)].resize(size_t(hidden) * ff / block * bytes);
        for (auto & b : e[size_t(p)]) b = char(rng() & 255);
    }
    auto source = [&](int, int id) {
        std::array<ExpertPayload, 3> out{};
        for (int p = 0; p < 3; ++p) { out[size_t(p)].type = types[size_t(p)]; out[size_t(p)].bytes = {raw[size_t(id)][size_t(p)].data(), raw[size_t(id)][size_t(p)].size()}; }
        return out;
    };
    std::vector<int> all(experts); for (int e = 0; e < experts; ++e) all[size_t(e)] = e;
    int fails = 0;
    const auto repack = [&](int e, bool tiles) { return repack_expert(source(0, e), hidden, ff, tiles); };
    size_t block = 0; for (const auto & part : repack(0, false)) block += part.size();
    char * pack = nullptr; check(cudaMallocHost(reinterpret_cast<void **>(&pack), block * experts));
    try {   // an error in a worker thread reaches the caller
        fill_expert_prepack(pack, block, experts, 4, [&](int e) -> std::array<std::vector<char>, 6> { if (e == 5) throw std::bad_alloc(); return repack(e, false); });
        std::puts("FAIL: an error while filling the pack was lost"); ++fails;
    } catch (const std::bad_alloc &) {}
    for (bool from_pack : {false, true}) for (bool with_miss_stream : {false, true}) {
        fill_expert_prepack(pack, block, experts, 4, [&](int e) { return repack(e, false); });
        cudaStream_t ms = nullptr;
        if (with_miss_stream) check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        {
            MixedExpertCache c(1, experts, hidden, ff, experts, size_t(64) << 20, source, nullptr);
            if (ms) c.set_miss_stream(ms);
            if (from_pack) c.set_prepacked([&](int, int id) -> const char * { return pack + size_t(id) * block; }, true);
            const auto bank = [&](const std::vector<int> & slots, int p) {  // the bytes of every expert, by expert
                check(cudaDeviceSynchronize());
                const Mat m = c.bank_mat(layer, p);
                const size_t one = m.fmt->row_bytes(m.cols) * size_t(m.rows / experts);
                std::vector<char> h(one * experts), out(h.size());
                check(cudaMemcpy(h.data(), m.p, h.size(), cudaMemcpyDeviceToHost));
                for (int e = 0; e < experts; ++e) std::memcpy(out.data() + size_t(e) * one, h.data() + size_t(slots[size_t(e)]) * one, one);
                return out;
            };
            std::array<std::vector<char>, 3> want;
            const auto s0 = c.prepare_for_compute(layer, all);
            for (int p = 0; p < 3; ++p) {
                const auto plain = bank(s0, p); const Mat m = c.bank_mat(layer, p); const size_t one = plain.size() / experts;
                want[size_t(p)].resize(plain.size());
                for (int e = 0; e < experts; ++e)
                    tqllm_cuda::tile_expert_rows(plain.data() + size_t(e) * one, want[size_t(p)].data() + size_t(e) * one, m.rows / experts, m.cols, tqllm_cuda::tiled_block_bytes(m.fmt->expert_kernel_id()));
                if (plain == want[size_t(p)]) { std::puts("FAIL: the test's format has no tiles"); ++fails; }
            }
            const std::function<void()> retile = [&] { fill_expert_prepack(pack, block, experts, 4, [&](int e) { return repack(e, true); }); };
            const auto [tiled, kept] = c.tile_resident_bank(layer, from_pack ? retile : std::function<void()>{});
            if (tiled != 3 || kept != 0) { std::printf("FAIL: %d tiled, %d kept\n", tiled, kept); ++fails; }
            const auto s1 = c.prepare_for_compute(layer, all);
            for (int p = 0; p < 3; ++p) if (bank(s1, p) != want[size_t(p)]) { std::printf("FAIL: projection %d not tiled in place\n", p); ++fails; }
            for (const char * how : {"release", "clear"}) {  // a long prompt borrows it, or drops the whole cache
                if (*how == 'r') c.release_bank(layer); else c.clear();
                const auto s2 = c.prepare_for_compute(layer, all);
                for (int p = 0; p < 3; ++p) if (bank(s2, p) != want[size_t(p)]) {
                    std::printf("FAIL: projection %d reloaded without tiles (%s, from %s, miss stream %d)\n", p, how, from_pack ? "a pack" : "the file", int(with_miss_stream)); ++fails; }
            }
            if (ms) c.set_miss_stream(nullptr);
        }
        if (ms) check(cudaStreamDestroy(ms));
    }
    {   // a prepack that nobody rewrites is an error, not garbage later
        fill_expert_prepack(pack, block, experts, 4, [&](int e) { return repack(e, false); });
        MixedExpertCache c(1, experts, hidden, ff, experts, size_t(64) << 20, source, nullptr);
        c.set_prepacked([&](int, int id) -> const char * { return pack + size_t(id) * block; }, true);
        bool threw = false; try { (void) c.tile_resident_bank(layer); } catch (const std::logic_error &) { threw = true; }
        if (!threw) { std::puts("FAIL: an untiled prepack was accepted"); ++fails; }
    }
    check(cudaFreeHost(pack));
    if (!fails) std::puts("tiled bank reload: ok");
    return fails ? 1 : 0;
} catch (const std::exception & e) { std::fprintf(stderr, "tiled bank reload: %s\n", e.what()); return 1; }
