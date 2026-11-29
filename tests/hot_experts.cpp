// Hot-expert placement (src/experts/hot_experts.hpp): most selected first, residents keep their slots, unselected
// experts are never placed, hits / misses follow the residency, re-plan steps; the length-keyed LRU bound.
#include "../src/experts/hot_experts.hpp"
#include <cstdio>
#include <map>
using tqllm::HotExperts;
static int failures = 0;
static void check(bool ok, const char * what) { if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; } }
static void test_lru() {
    std::map<uint32_t, int> m;
    std::map<uint32_t, uint64_t> use;
    uint64_t clock = 0;
    for (uint32_t n : {10u, 20u, 30u}) { tqllm::lru_bound(m, use, clock, n, 3); m[n] = 1; }
    check(m.size() == 3, "lru: fills to its bound");
    tqllm::lru_bound(m, use, clock, 10, 3);  // reuse: nothing dropped, 10 now the newest
    check(m.size() == 3, "lru: a cached key evicts nothing");
    tqllm::lru_bound(m, use, clock, 40, 3); m[40] = 1;  // drops 20, the least recently used
    check(m.size() == 3 && !m.count(20) && m.count(10) && m.count(30) && m.count(40), "lru: drops the least recently used");
}
int main() {
    test_lru();
    HotExperts h(8, 3);
    std::vector<std::pair<int, float>> hits, misses;
    const int a[3] = {5, 2, 7};
    const float w[3] = {0.5f, 0.3f, 0.2f};
    h.split(a, w, 3, hits, misses);
    check(hits.empty() && misses.size() == 3 && misses[0].first == 5, "nothing resident before a plan");
    const int b[2] = {5, 1};
    h.split(b, w, 2, hits, misses);
    auto up = h.replan();  // counts: 5:2, 1:1, 2:1, 7:1 -> 5, then ties by id: 1, 2
    check(up.size() == 3 && h.slot_of[5] >= 0 && h.slot_of[1] >= 0 && h.slot_of[2] >= 0 && h.slot_of[7] < 0, "most selected, ties by id");
    const int keep5 = h.slot_of[5];
    const int c[3] = {7, 7, 7};
    for (int i = 0; i < 3; ++i) h.split(c, w, 1, hits, misses);  // 7 -> 4 selections
    up = h.replan();
    check(up.size() == 1 && up[0].first == 7 && h.slot_of[5] == keep5, "one upload; a staying resident keeps its slot");
    check(h.slot_of[1] < 0 || h.slot_of[2] < 0, "the least selected resident made room");
    h.split(c, w, 1, hits, misses);
    check(hits.size() == 1 && hits[0].first == h.slot_of[7] && misses.empty(), "a resident expert is a hit at its slot");
    HotExperts none(4, 0);
    check(none.replan().empty(), "no slots, no uploads");
    HotExperts few(4, 4);
    const int d[1] = {3};
    few.split(d, w, 1, hits, misses);
    up = few.replan();
    check(up.size() == 1 && few.slot_of[0] < 0, "experts never selected are not placed");
    check(tqllm::hot_replan_step(16) && tqllm::hot_replan_step(1024) && !tqllm::hot_replan_step(17) && !tqllm::hot_replan_step(768), "re-plan steps");
    if (failures) return 1;
    std::puts("hot_experts: ok");
    return 0;
}
