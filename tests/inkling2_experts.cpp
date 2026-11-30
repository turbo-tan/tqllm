// Inkling-2 expert residency bookkeeping (src/models/inkling2/loop/inkling2_experts.hpp) on a fake stack of 16 experts:
// every expert reads back its own bytes through the pointer tables after place / grow / replan; pointers taken before a
// grow stay valid and keep their bytes (graphs captured at load read them: the 16 GB grow once freed the first block when
// all experts fit and decode hit an illegal address); grow_count's budget arithmetic.
#include "inkling2_experts.hpp"

#include <cstdio>
#include <cstring>

namespace EX = tqllm::inkling2_experts;

namespace {
constexpr int kE = 16;
constexpr size_t kW = 64, kA = 16;
bool ok = true;
void check(bool c, const char * what) { if (!c) { std::printf("FAIL: %s\n", what); ok = false; } }
uint8_t wbyte(int e, size_t i) { return uint8_t(e * 7 + int(i) * 3 + 1); }
uint8_t abyte(int e, size_t i) { return uint8_t(e * 13 + int(i) + 5); }

void make(EX::Experts & x) {
    x.E = kE; x.m.stride = kW; x.m.aux_stride = kA;
    x.hw = EX::Pinned(kW * kE); x.ha = EX::Pinned(kA * kE);
    for (int e = 0; e < kE; ++e) {
        for (size_t i = 0; i < kW; ++i) x.hw.as<uint8_t>()[size_t(e) * kW + i] = wbyte(e, i);
        for (size_t i = 0; i < kA; ++i) x.ha.as<uint8_t>()[size_t(e) * kA + i] = abyte(e, i);
    }
}
std::vector<const uint8_t *> table(const EX::Dev & t) {
    std::vector<const uint8_t *> v(kE);
    EX::ck(cudaMemcpy(v.data(), t.p, kE * sizeof(void *), cudaMemcpyDeviceToHost), "table");
    return v;
}
bool bytes_at(const uint8_t * p, int e, bool aux) {  // device or mapped-host address (UVA)
    std::vector<uint8_t> b(aux ? kA : kW);
    if (cudaMemcpy(b.data(), p, b.size(), cudaMemcpyDefault) != cudaSuccess) return false;
    for (size_t i = 0; i < b.size(); ++i)
        if (b[i] != (aux ? abyte(e, i) : wbyte(e, i))) return false;
    return true;
}
bool on_device(const uint8_t * p) {
    cudaPointerAttributes a{};
    return cudaPointerGetAttributes(&a, p) == cudaSuccess && a.type == cudaMemoryTypeDevice;
}
// every expert's bytes through the tables; `resident` experts point into device memory, the rest into host memory
bool all_read(EX::Experts & x, int resident) {
    const auto w = table(x.wp), a = table(x.ap);
    int dev = 0;
    for (int e = 0; e < kE; ++e) {
        if (!bytes_at(w[size_t(e)], e, false) || !bytes_at(a[size_t(e)], e, true)) return false;
        const bool d = on_device(w[size_t(e)]);
        if (d != (x.slot_of[size_t(e)] >= 0) || d != on_device(a[size_t(e)])) return false;
        dev += d;
    }
    return dev == resident;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("inkling2-experts: no CUDA device, skipped\n"); return 0; }
    cudaStream_t s; EX::ck(cudaStreamCreate(&s), "stream");

    // grow_count: room beyond the margin in whole experts-per-layer, capped by E and by an explicit budget
    check(EX::grow_count(1000, 100, 100, 5, 16, SIZE_MAX) == 9, "grow_count: (1000 - 100) / 100 = 9");
    check(EX::grow_count(5000, 100, 100, 5, 16, SIZE_MAX) == 11, "grow_count: capped at E - share");
    check(EX::grow_count(800, 100, 100, 5, 16, 800) == 3, "grow_count: budget 800 with 500 used leaves 3");
    check(EX::grow_count(50, 100, 100, 5, 16, SIZE_MAX) == 0, "grow_count: free below the margin adds none");
    check(EX::grow_count(1000, 100, 100, 16, 16, SIZE_MAX) == 0, "grow_count: all resident adds none");

    // pool_pages (1.9.0 bug, RTX 3090 --np 32 --context 131072): free 21.45 GB, experts 15.72 GB, later 1.3 GB, 65.5 KB pages,
    // 148,945 pages for every slot at 4096. 1.9.0 kept all experts first (expert_floor = all experts): 3.22 GB = 33 %, and
    // 32 long answers ran out of pages and ended early. Now the pages come first and the experts keep at least top-k.
    {
        const size_t page = 65536 + 1536, all = 148945, floor_pages = 32 * 32, GB = 1000000000ull;
        check(EX::pool_pages(size_t(21.45 * GB), size_t(1.3 * GB), size_t(15.72 * GB), all, floor_pages, page) < all,
              "pool_pages: experts first (the 1.9.0 rule) leaves slots short");
        check(EX::pool_pages(size_t(21.45 * GB), size_t(1.3 * GB), size_t(15.72 * GB) * 8 / 128, all, floor_pages, page) == all,
              "pool_pages: pages first covers every slot at its full context");
        check(EX::pool_pages(4 * GB, 1300000000ull, GB, all, floor_pages, page) == (4 * GB - 1300000000ull - GB) / page,
              "pool_pages: a small card gets what fits");
        check(EX::pool_pages(size_t(1 * GB), size_t(1.3 * GB), size_t(1 * GB), all, floor_pages, page) == floor_pages,
              "pool_pages: never under the floor");
    }

    {   // partial -> grow -> replan
        EX::Experts x; make(x);
        EX::place(x, 5, s);
        check(x.m.wp && x.m.ap, "partial placement reads through the tables");
        check(all_read(x, 5), "place 5: every expert reads its bytes, 5 on the device");
        const auto before = table(x.wp), abefore = table(x.ap);
        EX::grow(x, 9, s);
        check(all_read(x, 9), "grow to 9: every expert reads its bytes, 9 on the device");
        bool kept = true;
        for (int e = 0; e < 5; ++e) kept = kept && bytes_at(before[size_t(e)], e, false) && bytes_at(abefore[size_t(e)], e, true);
        check(kept, "grow: pointers taken before it still hold their experts (no move, no free)");
        bool threw = false;
        try { EX::grow(x, 12, s); } catch (const std::exception &) { threw = true; }
        check(threw, "grow runs once per stack");
        std::vector<char> want(kE, 0);
        for (int e : {0, 1, 2, 10, 11, 12, 13, 14, 15}) want[size_t(e)] = 1;
        const int moved = EX::replan(x, want, s);
        check(moved == 6, "replan: the 6 wanted experts not on the device move, the 3 already there stay");
        check(all_read(x, 9), "replan: every expert reads its bytes, 9 on the device");
        bool right = true;
        for (int e = 0; e < kE; ++e) right = right && ((x.slot_of[size_t(e)] >= 0) == bool(want[size_t(e)]));
        check(right, "replan: exactly the wanted experts are resident");
    }
    {   // grow to every expert: still behind the tables, first block untouched (the 16 GB illegal-address case)
        EX::Experts x; make(x);
        EX::place(x, 5, s);
        const auto before = table(x.wp);
        EX::grow(x, kE, s);
        check(x.m.wp != nullptr, "grow to E keeps the pointer tables (graphs captured over them stay valid)");
        check(all_read(x, kE), "grow to E: every expert on the device and reads its bytes");
        bool kept = true;
        for (int e = 0; e < 5; ++e) kept = kept && bytes_at(before[size_t(e)], e, false);
        check(kept, "grow to E: pointers taken before it still hold their experts");
    }
    {   // whole stack at load: no tables
        EX::Experts x; make(x);
        EX::place(x, kE, s);
        check(x.m.wp == nullptr && x.m.w != nullptr && bytes_at(x.m.w + kW * 7, 7, false), "full placement: one block, no tables");
        bool threw = false;
        try { EX::grow(x, kE, s); } catch (const std::exception &) { threw = true; }
        check(threw, "grow refuses a fully resident stack");
    }
    cudaStreamDestroy(s);
    std::printf(ok ? "inkling2-experts: PASS\n" : "inkling2-experts: FAIL\n");
    return ok ? 0 : 1;
}
