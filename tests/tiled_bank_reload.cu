// A bank tiled in place (every expert resident, no pack in RAM) that a long prompt borrowed must be reloaded as tiles: the
// kernels read tiles from then on. Untiled reloads gave garbage answers on PCs with little RAM.
#include "quant_kernels.cuh"
#include "tq3_expert_cache.hpp"
#include "weight_format.hpp"
#include <cstdio>
#include <cstring>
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
    for (bool with_miss_stream : {false, true}) {
        cudaStream_t ms = nullptr;
        if (with_miss_stream) check(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        {
            MixedExpertCache c(1, experts, hidden, ff, experts, size_t(64) << 20, source, nullptr);
            if (ms) c.set_miss_stream(ms);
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
            const auto [tiled, kept] = c.tile_resident_bank(layer);
            if (tiled != 3 || kept != 0) { std::printf("FAIL: %d tiled, %d kept\n", tiled, kept); ++fails; }
            const auto s1 = c.prepare_for_compute(layer, all);
            for (int p = 0; p < 3; ++p) if (bank(s1, p) != want[size_t(p)]) { std::printf("FAIL: projection %d not tiled in place\n", p); ++fails; }
            c.release_bank(layer);  // a long prompt borrows it
            const auto s2 = c.prepare_for_compute(layer, all);
            for (int p = 0; p < 3; ++p) if (bank(s2, p) != want[size_t(p)]) { std::printf("FAIL: projection %d reloaded without tiles (miss stream %d)\n", p, int(with_miss_stream)); ++fails; }
            if (ms) c.set_miss_stream(nullptr);
        }
        if (ms) check(cudaStreamDestroy(ms));
    }
    if (!fails) std::puts("tiled bank reload: ok");
    return fails ? 1 : 0;
} catch (const std::exception & e) { std::fprintf(stderr, "tiled bank reload: %s\n", e.what()); return 1; }
