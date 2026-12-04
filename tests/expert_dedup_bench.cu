// Bench only: grouped dedup expert matvec at the Flash-Next decode shape (G distinct experts of a 512-slot bank, the
// calls rotating over disjoint expert sets so the weights stream from DRAM as in decode, not from L2), isolated from
// copies; prints us and effective GB/s per format. Qwen3.6-35B-A3B (UD-Q4_K_M) expert shapes: gate/up Q4_K, down Q5_K.
// usage: expert-dedup-bench [groups=16] [cols_per_group=2] [iters=200] [pad=0] [case substring]
#include <algorithm>
#include "weight_format.hpp"
#include "quant_kernels.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <functional>
int main(int argc, char ** argv) {
    const int G = argc > 1 ? std::atoi(argv[1]) : 16, C = argc > 2 ? std::atoi(argv[2]) : 2, iters = argc > 3 ? std::atoi(argv[3]) : 200;
    const int pad = argc > 4 ? std::atoi(argv[4]) : 0;  // empty groups (slot -1) after the G real ones, as a launch sized by an upper bound
    const int slots = 512, ntok = 8, DS = tqllm_cuda::kDedupStride;
    std::mt19937 g(7);
    struct Case { unsigned ty; int bb, rows, cols; const char * what; };
    for (const Case cs : {Case{22, 82, 640, 2560, "gate/up IQ2_S"}, Case{16, 66, 640, 2560, "gate/up IQ2_XXS"}, Case{17, 74, 640, 2560, "gate/up IQ2_XS"}, Case{18, 98, 640, 2560, "gate/up IQ3_XXS"}, Case{21, 110, 640, 2560, "gate/up IQ3_S"},
                          Case{20, 144, 2560, 640, "down IQ4_NL"},
                          Case{323, 152, 640, 2560, "gate/up NVF4"}, Case{323, 152, 2560, 640, "down NVF4"}, Case{302, 72, 2560, 640, "down GSQ_Q2_0"},
                          Case{12, 144, 512, 2048, "gate/up Q4_K 35B"}, Case{13, 176, 2048, 512, "down Q5_K 35B"},
                          Case{330, 162, 640, 2560, "gate/up FNT4"}, Case{331, 202, 640, 2560, "gate/up FNT5"}, Case{332, 242, 640, 2560, "gate/up FNT6"},
                          Case{330, 162, 2560, 640, "down FNT4"}, Case{333, 282, 2560, 640, "down FNT7"},
                          Case{338, 162, 640, 2560, "gate/up FNT4X"}, Case{339, 202, 640, 2560, "gate/up FNT5X"}, Case{340, 242, 640, 2560, "gate/up FNT6X"},
                          Case{338, 162, 2560, 640, "down FNT4X"}, Case{339, 202, 2560, 640, "down FNT5X"}, Case{340, 242, 2560, 640, "down FNT6X"},
                          Case{341, 282, 2560, 640, "down FNT7X"}, Case{331, 202, 2560, 640, "down FNT5"}, Case{332, 242, 2560, 640, "down FNT6"},
                          // Qwen4-35B-A3B: UD-IQ4_XS (gate/up IQ4_XS, down IQ4_NL / IQ4_XS) vs FNT-512 (334-337) and TQT experts (306)
                          Case{23, 136, 512, 2048, "gate/up IQ4_XS q4"}, Case{23, 136, 2048, 512, "down IQ4_XS q4"}, Case{20, 144, 2048, 512, "down IQ4_NL q4"},
                          Case{335, 162, 512, 2048, "gate/up FNT5/512 q4"}, Case{336, 194, 512, 2048, "gate/up FNT6/512 q4"},
                          Case{337, 226, 2048, 512, "down FNT7/512 q4"}, Case{306, 66, 512, 2048, "gate/up TQT q4"}, Case{306, 66, 2048, 512, "down TQT q4"}}) {
        if (argc > 5 && !std::strstr(cs.what, argv[5])) continue;
        const bool fnt640 = (cs.ty >= 330 && cs.ty <= 333) || (cs.ty >= 338 && cs.ty <= 341);  // FNT-k / FNT-kX: bb bytes per 640 weights (FP16 scale first)
        const bool fnt = fnt640 || (cs.ty >= 334 && cs.ty <= 337) || cs.ty == 306;  // FNT-512: per 512; TQT: per 128
        const int be = fnt640 ? 640 : cs.ty == 306 ? 128 : fnt ? 512 : 256;
        std::vector<char> raw(size_t(cs.rows) * slots * cs.cols / be * cs.bb);
        for (auto & c : raw) c = char(g() & 255);
        const __half d = __float2half(0.001f);
        for (size_t b = 0; b < raw.size() / cs.bb; ++b) {
            if (cs.ty == 323) {  // F32 global, 8 E4M3 group scales (0x38 = 1.0) per 128 weights
                for (int h = 0; h < 2; ++h) { const float gs = 0.02f; std::memcpy(raw.data() + b * cs.bb + h * 76, &gs, 4); std::memset(raw.data() + b * cs.bb + h * 76 + 4, 0x38, 8); }
                continue;
            }
            if (fnt) { std::memcpy(raw.data() + b * cs.bb, &d, 2); continue; }
            if (cs.ty == 302) { for (int q = 0; q < 4; ++q) std::memcpy(raw.data() + b * cs.bb + q * 18, &d, 2); continue; }
            if (cs.ty == 20) for (int q = 0; q < 8; ++q) std::memcpy(raw.data() + b * cs.bb + q * 18, &d, 2);
            else std::memcpy(raw.data() + b * cs.bb, &d, 2);
        }
        const tqllm::Upload up = [](const void * h, size_t n) { void * p = nullptr; cudaMalloc(&p, n); cudaMemcpy(p, h, n, cudaMemcpyHostToDevice); return static_cast<const void *>(p); };
        const auto m = tqllm::expert_weight_format(cs.ty)->load(raw, cs.rows * slots, cs.cols, up, nullptr);
        std::vector<__half> x(size_t(ntok) * cs.cols, __float2half(0.01f));
        __half * dx; cudaMalloc(&dx, x.size() * 2); cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
        __nv_bfloat16 * dy; cudaMalloc(&dy, size_t(ntok) * 10 * cs.rows * 2);
        const int per = std::max(120, G + pad), R = std::max(1, slots / std::max(1, G));  // R maps over disjoint experts
        std::vector<int> map(size_t(per) * R * DS, -1);
        for (int q = 0; q < G * R; ++q) {
            int * e = map.data() + (size_t(q / G) * per + q % G) * DS; e[0] = (q * 37) % slots; e[1] = C;
            for (int c = 0; c < C; ++c) { e[2 + c] = (q + c) % ntok; e[2 + tqllm_cuda::kDedupCols + c] = (q * C + c) % 40; }
        }
        int * dm; cudaMalloc(&dm, map.size() * 4); cudaMemcpy(dm, map.data(), map.size() * 4, cudaMemcpyHostToDevice);
        int rot = 0;
        auto call = [&] { m.fmt->expert_matvec_dedup(m, dx, dy, cs.rows, dm + size_t(rot++ % R) * per * DS, G + pad, nullptr); };
        for (int i = 0; i < 20; ++i) call();
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) call();
        cudaEventRecord(e1); cudaEventSynchronize(e1); float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        const double bytes = double(raw.size()) / slots * G;
        std::printf("dedup %-16s G=%d cols=%d: %7.2f us  %6.0f GB/s\n", cs.what, G, C, 1000.f * ms / iters, bytes * iters / (ms / 1000) / 1e9);
        {  // TQFN_TILED layout: same output bits, timing of the lane-contiguous code tiles
            const int bpb = tqllm_cuda::tiled_block_bytes(m.fmt->expert_kernel_id());
            if (bpb) {
                const size_t tb = size_t(cs.rows) * slots * (cs.cols / 32) * bpb;
                std::vector<char> h(tb), t(tb);
                cudaMemcpy(h.data(), m.p, tb, cudaMemcpyDeviceToHost);
                tqllm_cuda::tile_expert_rows(h.data(), t.data(), cs.rows * slots, cs.cols, bpb);
                void * dt; cudaMalloc(&dt, tb); cudaMemcpy(dt, t.data(), tb, cudaMemcpyHostToDevice);
                tqllm::Mat mt = m; mt.p = dt;
                std::vector<__nv_bfloat16> ref(size_t(ntok) * 10 * cs.rows), got(ref.size());
                cudaMemset(dy, 0, ref.size() * 2); rot = 0; call(); cudaDeviceSynchronize(); cudaMemcpy(ref.data(), dy, ref.size() * 2, cudaMemcpyDeviceToHost);
                tqllm_cuda::set_tiled_experts(true);
                auto callt = [&] { mt.fmt->expert_matvec_dedup(mt, dx, dy, cs.rows, dm + size_t(rot++ % R) * per * DS, G, nullptr); };
                cudaMemset(dy, 0, got.size() * 2); rot = 0; callt(); cudaDeviceSynchronize(); cudaMemcpy(got.data(), dy, got.size() * 2, cudaMemcpyDeviceToHost);
                for (int i = 0; i < 20; ++i) callt();
                cudaEventRecord(e0); for (int i = 0; i < iters; ++i) callt(); cudaEventRecord(e1); cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                std::printf("   tiled: %7.2f us  %6.0f GB/s  bit-identical: %s\n", 1000.f * ms / iters, bytes * iters / (ms / 1000) / 1e9, std::memcmp(ref.data(), got.data(), ref.size() * 2) == 0 ? "yes" : "NO");
                tqllm_cuda::set_tiled_experts(false); cudaFree(dt);
            }
        }
        if (cs.ty != 20) {  // paired gate + up (same matrix twice stands in for up): one launch vs two
            __nv_bfloat16 * dy2; cudaMalloc(&dy2, size_t(ntok) * 10 * cs.rows * 2);
            auto two = [&] { call(); call(); };
            auto pair = [&] { m.fmt->expert_matvec_dedup2(m, m, dx, dy, dy2, cs.rows, dm + size_t(rot++ % R) * per * DS, G + pad, nullptr); };
            for (auto [nm, fn] : {std::pair<const char *, std::function<void()>>{"two launches", two}, {"paired", pair}}) {
                for (int i = 0; i < 20; ++i) fn();
                cudaEventRecord(e0); for (int i = 0; i < iters; ++i) fn(); cudaEventRecord(e1); cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1); std::printf("   gate+up %-12s %7.2f us\n", nm, 1000.f * ms / iters);
            }
            rot = 0; pair(); cudaDeviceSynchronize(); std::vector<__nv_bfloat16> a1(size_t(ntok) * 10 * cs.rows), a2(a1.size()), b1(a1.size());
            rot = 0; call(); cudaDeviceSynchronize(); cudaMemcpy(a1.data(), dy, a1.size() * 2, cudaMemcpyDeviceToHost);
            rot = 0; pair(); cudaDeviceSynchronize(); cudaMemcpy(b1.data(), dy, b1.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(a2.data(), dy2, a2.size() * 2, cudaMemcpyDeviceToHost);
            std::printf("   paired bit-identical: %s\n", std::memcmp(a1.data(), b1.data(), a1.size() * 2) == 0 && std::memcmp(a1.data(), a2.data(), a1.size() * 2) == 0 ? "yes" : "NO");
            cudaFree(dy2);
        }
        cudaFree(dx); cudaFree(dy); cudaFree(dm);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
