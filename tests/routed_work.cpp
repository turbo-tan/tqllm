// experts/routed_work.hpp: every assignment lands in exactly one row of one slice, in the slot of its expert, within the limits.
#include "experts/routed_work.hpp"

#include <cstdio>
#include <random>

using namespace tqllm;

static int failed = 0;
#define EXPECT(cond) do { if (!(cond)) { std::printf("FAIL line %d: %s\n", __LINE__, #cond); failed = 1; } } while (0)

static void work(std::mt19937 & rng) {
    const int E = 37, K = 4, tokens = 400;
    std::vector<int> ids(size_t(tokens) * K);
    for (auto & e : ids) e = int(rng() % E) * int(rng() % 2);  // expert 0 gets half of everything
    const int tail = route_tail_start(tokens, K);
    EXPECT(tail == (400 - 256) * K && route_tail_start(10, K) == 0);
    RoutedWork w;
    for (int round = 0; round < 2; ++round) {  // a second build starts clean
        w.build(ids.data(), ids.size(), E, tail, "test");
        size_t sum = 0;
        for (int e = 0; e < E; ++e) {
            int n = 0, t = 0;
            for (size_t a = 0; a < ids.size(); ++a) if (ids[a] == e) { EXPECT(w.of[size_t(e)][size_t(n)] == int(a)); ++n; t += int(a) >= tail; }
            EXPECT(w.total[size_t(e)] == n && w.tail[size_t(e)] == t && w.of[size_t(e)].size() == size_t(n));
            sum += size_t(n);
        }
        EXPECT(sum == ids.size());
    }
    for (int bad : {-1, E}) {
        auto broken = ids;
        broken[17] = bad;
        bool threw = false;
        try { w.build(broken.data(), broken.size(), E, tail, "test"); } catch (const std::runtime_error &) { threw = true; }
        EXPECT(threw);
    }
}

static void slices(std::mt19937 & rng) {
    for (int trial = 0; trial < 500; ++trial) {
        const int E = 1 + int(rng() % 40), K = 1 + int(rng() % 8), slots = E + int(rng() % 5);
        const int tokens = 1 + int(rng() % 200), max_rows = 1 + int(rng() % 300), max_group = 1 + int(rng() % 300);
        std::vector<int> ids(size_t(tokens) * size_t(K));
        for (auto & e : ids) e = int(rng() % E);
        RoutedWork w;
        w.build(ids.data(), ids.size(), E, 0, "test");
        std::vector<int> lot(static_cast<size_t>(E)), slot_of(static_cast<size_t>(slots));
        for (int e = 0; e < E; ++e) lot[size_t(e)] = e;
        for (int z = 0; z < slots; ++z) slot_of[size_t(z)] = z;
        std::shuffle(lot.begin(), lot.end(), rng);
        std::shuffle(slot_of.begin(), slot_of.end(), rng);
        std::vector<int> seen(ids.size(), 0);
        for_each_slice(lot, slot_of, w.of, max_rows, max_group, [&](const GatheredSlice & s) {
            EXPECT(s.rows > 0 && s.rows <= max_rows && s.cap <= std::min(max_rows, max_group));
            std::vector<int> block(GatheredLists::ints(slots, s) + 1, -7);
            const GatheredLists l(block.data(), slots, s, w.of, K);
            EXPECT(block.back() == -7 && l.assignment + s.rows == &block.back());
            std::vector<int> row_used(size_t(s.rows), 0);
            for (int z = 0; z < slots; ++z) for (int j = 0; j < l.counts[z]; ++j) {
                const int r = l.groups[size_t(z) * size_t(s.cap) + size_t(j)], a = l.assignment[r];
                ++row_used[size_t(r)]; ++seen[size_t(a)];
                size_t i = 0;
                while (slot_of[i] != z) ++i;
                EXPECT(ids[size_t(a)] == lot[i] && l.token[r] == a / K);
            }
            for (int u : row_used) EXPECT(u == 1);
        });
        for (int n : seen) EXPECT(n == 1);
    }
}

int main() {
    std::mt19937 rng(332);
    work(rng);
    slices(rng);
    std::vector<std::pair<int, int>> scored{{5, 9}, {7, 3}, {5, 2}, {1, 1}};
    EXPECT((take_top_scored(scored, 3) == std::vector<int>{3, 2, 9}));
    EXPECT(take_top_scored(scored, 0).empty() && take_top_scored(scored, 9).size() == 4);
    if (!failed) std::puts("routed work: ok");
    return failed;
}
