// Bench only: the decode kernels over expert slots of several rates (fnt_slots.cu) at the Qwen4-35B verify shape, against
// the fixed-rate kernels on a bank of one rate, and the dense projections of the same model per weight format.
// "slots mixed" uses the rate shares of a mixed file; "slots kN" is the same launch over slots that all hold rate N, so
// its distance to "fixed kN" is the cost of the kernel and the distance to "slots mixed" the cost of mixing rates.
// usage: fnt-slots-bench [experts per launch=36] [columns per expert=2] [iters=300]
#include "fnt_slots.hpp"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;
namespace {
constexpr int kExperts = 256, kRows = 8, kStride = tqllm_cuda::kDedupStride, kColsMax = tqllm_cuda::kDedupCols;
const uint32_t kType[9] = {0, 0, GGML_FNT2G512, GGML_FNT3G512, GGML_FNT4G512, GGML_FNT5G512, GGML_FNT6G512, GGML_FNT7G512, GGML_FNT8G512};
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Mem {
    std::vector<void *> all;
    ~Mem() { for (void * p : all) cudaFree(p); }
    void * put(const void * h, size_t n) { void * p = nullptr; ck(cudaMalloc(&p, n)); all.push_back(p); ck(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice)); return p; }
};
double us_per_call(int iters, const std::function<void()> & fn) {
    for (int i = 0; i < 20; ++i) fn();
    cudaEvent_t a, b; ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    ck(cudaEventRecord(a)); for (int i = 0; i < iters; ++i) fn();
    ck(cudaEventRecord(b)); ck(cudaEventSynchronize(b));
    float ms = 0; ck(cudaEventElapsedTime(&ms, a, b)); ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    return 1e3 * ms / iters;
}
std::vector<char> random_expert(int rows, int cols, int k, std::mt19937 & rng) {
    const size_t gb = 2 + size_t(k) * 32;
    std::vector<char> b(size_t(rows) * size_t(cols / 512) * gb);
    for (char & c : b) c = char(rng());
    const __half s = __float2half(0.004f);
    for (size_t g = 0; g < b.size(); g += gb) std::memcpy(b.data() + g, &s, 2);
    return b;
}
// one bank of `rate[e]` slots of their own size
Mat slot_bank(int rows, int cols, const std::vector<int> & rate, Mem & mem, std::mt19937 & rng) {
    std::vector<char> host; std::vector<uint64_t> at; size_t widest = 0;
    for (int k : rate) {
        const auto raw = random_expert(rows, cols, k, rng);
        const size_t size = fnt_slot_bytes(rows, cols, k);
        const auto s = fnt_slot(raw.data(), raw.size(), kType[k], rows, cols, size);
        at.push_back(host.size()); host.insert(host.end(), s.begin(), s.end()); widest = std::max(widest, size);
    }
    Mat m{mem.put(host.data(), host.size()), GGML_FNT_SLOTS, int(rate.size()) * rows, cols, nullptr, weight_format(GGML_FNT_SLOTS), nullptr, uint32_t(widest)};
    m.meta = mem.put(at.data(), at.size() * sizeof(uint64_t));
    return m;
}
Mat fixed_bank(int rows, int cols, int k, Mem & mem, std::mt19937 & rng) {
    std::vector<char> raw;
    for (int e = 0; e < kExperts; ++e) { const auto b = random_expert(rows, cols, k, rng); raw.insert(raw.end(), b.begin(), b.end()); }
    return weight_format(kType[k])->load(raw, rows * kExperts, cols, [&](const void * h, size_t n) { return mem.put(h, n); }, nullptr);
}
}  // namespace

int main(int argc, char ** argv) {
    const int G = argc > 1 ? std::atoi(argv[1]) : 36, C = argc > 2 ? std::atoi(argv[2]) : 2, iters = argc > 3 ? std::atoi(argv[3]) : 300;
    if (G < 1 || G > 64 || C < 1 || C > kColsMax) { std::printf("experts per launch 1..64, columns 1..%d\n", kColsMax); return 2; }
    std::mt19937 rng(7);
    std::printf("%d experts per launch, %d columns each\n", G, C);
    struct Role { const char * name; int rows, cols; bool pair; std::vector<int> share; };  // share[k]: experts of 256 at rate k
    for (const Role & r : {Role{"gate+up", 512, 2048, true, {0, 0, 60, 167, 26, 2, 1}}, Role{"down", 2048, 512, false, {0, 0, 0, 66, 168, 20, 2}}}) {
        Mem mem;
        const int R = kExperts / G, A = kRows * 8;
        std::vector<int> order(static_cast<size_t>(kExperts)), map;
        for (int e = 0; e < kExperts; ++e) order[size_t(e)] = e;
        std::shuffle(order.begin(), order.end(), rng);
        for (int q = 0; q < G * R; ++q) {  // R maps over disjoint experts: the weights come from memory, not from L2
            std::vector<int> e(static_cast<size_t>(kStride), 0); e[0] = order[size_t(q)]; e[1] = C;
            for (int c = 0; c < C; ++c) { e[size_t(2 + c)] = (q + c) % kRows; e[size_t(2 + kColsMax + c)] = (q % G * C + c) % A; }
            map.insert(map.end(), e.begin(), e.end());
        }
        const int * dm = static_cast<const int *>(mem.put(map.data(), map.size() * sizeof(int)));
        std::vector<__half> xh(size_t(A) * size_t(r.cols), __float2half(0.01f)); std::vector<__nv_bfloat16> yh(size_t(A) * size_t(r.rows));
        const __half * x = static_cast<const __half *>(mem.put(xh.data(), xh.size() * 2));
        __nv_bfloat16 * ya = static_cast<__nv_bfloat16 *>(mem.put(yh.data(), yh.size() * 2)), * yb = static_cast<__nv_bfloat16 *>(mem.put(yh.data(), yh.size() * 2));
        const auto time = [&](const Mat & a, const Mat & b) {
            int i = 0;
            return us_per_call(iters, [&] {
                const int * m = dm + size_t(i++ % R) * size_t(G) * kStride;
                if (r.pair) a.fmt->expert_matvec_dedup2_rot(a, b, x, ya, yb, r.rows, m, G, nullptr);
                else a.fmt->expert_matvec_dedup_rot(a, x, ya, r.rows, m, G, nullptr);
            });
        };
        std::vector<int> mixed;
        for (size_t k = 0; k < r.share.size(); ++k) mixed.insert(mixed.end(), size_t(r.share[k]), int(k));
        mixed.resize(size_t(kExperts), 3);
        std::printf("%-8s slots mixed %7.1f us\n", r.name, time(slot_bank(r.rows, r.cols, mixed, mem, rng), slot_bank(r.rows, r.cols, mixed, mem, rng)));
        for (int k = 2; k <= 8; ++k) {
            Mem own;
            const std::vector<int> one(size_t(kExperts), k);
            const double f = time(fixed_bank(r.rows, r.cols, k, own, rng), fixed_bank(r.rows, r.cols, k, own, rng));
            const double s = time(slot_bank(r.rows, r.cols, one, own, rng), slot_bank(r.rows, r.cols, one, own, rng));
            std::printf("%-8s k%d: fixed %7.1f us, slots %7.1f us\n", r.name, k, f, s);
        }
    }
    struct Shape { const char * name; int rows, cols; };
    struct Type { const char * name; uint32_t type; };
    for (const Shape & s : {Shape{"qkv", 8192, 2048}, Shape{"gate", 4096, 2048}, Shape{"out", 2048, 4096}, Shape{"hc down", 256, 8192}, Shape{"hc up", 8192, 256}})
        for (const Type & t : {Type{"TQT", 306}, Type{"Q4_K", 12}, Type{"Q5_K", 13}, Type{"Q6_K", 14}, Type{"Q8_0", 8}}) {
            Mem mem;
            std::vector<char> raw(gguf_tensor_bytes(t.type, {uint64_t(s.cols), uint64_t(s.rows)}, "bench"));
            for (char & c : raw) c = char(rng() % 0x3C);
            std::vector<Mat> ms;
            for (int i = 0; i < 16; ++i) ms.push_back(weight_format(t.type)->load(raw, s.rows, s.cols, [&](const void * h, size_t n) { return mem.put(h, n); }, nullptr));
            std::vector<__half> xh(size_t(16) * size_t(s.cols), __float2half(0.01f)); std::vector<float> yh(size_t(16) * size_t(s.rows));
            const __half * x = static_cast<const __half *>(mem.put(xh.data(), xh.size() * 2)); float * y = static_cast<float *>(mem.put(yh.data(), yh.size() * 4));
            std::printf("dense %-8s %-5s", s.name, t.name);
            for (int n : {1, 4, 6, 8}) { int i = 0; std::printf("  n=%d %7.1f us", n, us_per_call(iters, [&] { const Mat & m = ms[size_t(i++ % 16)]; m.fmt->matvec_f32(m, x, y, n, nullptr); })); }
            std::printf("\n");
            const WeightFormat * f = weight_format(t.type)->expert_format();
            if (!f || !f->has_matvec_f32_rot()) continue;
            for (Mat & m : ms) m.fmt = f;
            __half * xr = static_cast<__half *>(mem.put(xh.data(), xh.size() * 2));
            for (const bool rot : {false, true}) {
                std::printf("dense %-8s %-5s", s.name, rot ? "x-rot" : "x-row");  // the expert view: rotated once / one read per row
                for (int n : {1, 4, 6, 8}) { int i = 0; std::printf("  n=%d %7.1f us", n, us_per_call(iters, [&] { const Mat & m = ms[size_t(i++ % 16)];
                    if (rot) { f->rot128_rows(x, xr, n, s.cols, nullptr); f->matvec_f32_rot(m, xr, y, n, nullptr); } else f->matvec_f32(m, x, y, n, nullptr); })); }
                std::printf("\n");
            }
        }
    return 0;
}
