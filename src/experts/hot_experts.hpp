#pragma once
// Hot experts for an engine whose routed experts live in RAM: a fixed number of slots per layer on the card holds the
// experts selected most often so far. Pure host logic (tests/hot_experts.cpp).
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace tqllm {

struct HotExperts {
    std::vector<int> slot_of;    // [experts] -> slot, -1 when not resident
    std::vector<int> expert_in;  // [slots] -> expert, -1 when empty
    std::vector<uint64_t> counts;
    HotExperts(int experts = 0, int slots = 0) : slot_of(size_t(experts), -1), expert_in(size_t(slots), -1), counts(size_t(experts), 0) {}

    // the experts to upload, as (expert, slot): the `slots` most selected (ties: lower id), keeping the residents that stay
    // (their slots do not move) and never placing an expert that was not selected yet
    std::vector<std::pair<int, int>> replan() {
        const int experts = int(counts.size()), slots = int(expert_in.size());
        std::vector<int> order(static_cast<size_t>(experts));
        for (int e = 0; e < experts; ++e) order[size_t(e)] = e;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[size_t(a)] > counts[size_t(b)]; });
        std::vector<char> want(static_cast<size_t>(experts), 0);
        for (int i = 0; i < std::min(slots, experts); ++i)
            if (counts[size_t(order[size_t(i)])]) want[size_t(order[size_t(i)])] = 1;
        std::vector<int> free_slots;
        for (int s = slots - 1; s >= 0; --s) {
            const int e = expert_in[size_t(s)];
            if (e >= 0 && want[size_t(e)]) continue;
            if (e >= 0) slot_of[size_t(e)] = -1;
            expert_in[size_t(s)] = -1;
            free_slots.push_back(s);
        }
        std::vector<std::pair<int, int>> uploads;
        for (int i = 0; i < std::min(slots, experts) && !free_slots.empty(); ++i) {
            const int e = order[size_t(i)];
            if (!want[size_t(e)] || slot_of[size_t(e)] >= 0) continue;
            const int s = free_slots.back();
            free_slots.pop_back();
            slot_of[size_t(e)] = s;
            expert_in[size_t(s)] = e;
            uploads.push_back({e, s});
        }
        return uploads;
    }
    // one token's selection (counted) split into resident hits (slot, weight) and misses (expert, weight)
    void split(const int * ids, const float * w, int k, std::vector<std::pair<int, float>> & hits, std::vector<std::pair<int, float>> & misses) {
        hits.clear(); misses.clear();
        for (int i = 0; i < k; ++i) {
            ++counts[size_t(ids[i])];
            const int s = slot_of.empty() ? -1 : slot_of[size_t(ids[i])];
            if (s >= 0) hits.push_back({s, w[i]}); else misses.push_back({ids[i], w[i]});
        }
    }
};
// A cache keyed by length (the Vulkan engine's prompt graphs, one set per chunk length) bounded to `cap` keys: marks n as
// used now and, when n is new and the cache full, drops the least recently used key. use / clock: the caller's stamps.
template <class Map>
void lru_bound(Map & m, std::map<uint32_t, uint64_t> & use, uint64_t & clock, uint32_t n, size_t cap) {
    use[n] = ++clock;
    while (!m.empty() && m.size() >= cap && !m.count(n)) {
        auto victim = m.begin();
        for (auto it = m.begin(); it != m.end(); ++it)
            if (use[it->first] < use[victim->first]) victim = it;
        m.erase(victim);
    }
}
// steps (tokens) after which the resident set is re-planned
inline bool hot_replan_step(uint64_t step) { return step == 16 || step == 64 || step == 256 || (step >= 512 && step % 512 == 0); }

}  // namespace tqllm
