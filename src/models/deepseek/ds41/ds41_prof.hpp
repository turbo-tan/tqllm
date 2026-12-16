#pragma once
// TQLLM_DEBUG=ds41_prof: per prefill chunk and per request, the wall time split by phase (each phase ends with a stream
// synchronize, so the split costs a little speed while the key is on), the routed-expert bank traffic and this
// process's storage reads. Off: no synchronize, no counter reads.

#include "debug.hpp"
#include "tq3_expert_cache.hpp"

#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>

namespace tqllm {

struct Ds41Prof {
    using Clock = std::chrono::steady_clock;
    enum Phase { relay_wait, embed, attn, index, route, load, expert, relay_send, head, phases };
    static constexpr const char *names[phases] = {"relay_wait", "embed", "attn", "index", "route",
                                                  "load", "expert", "relay_send", "head"};

    struct Totals {
        double ms[phases]{}, wall_ms = 0;
        uint64_t chunks = 0, tokens = 0, waves = 0, unique = 0, requested = 0;
        uint64_t hits = 0, misses = 0, evictions = 0, upload_bytes = 0, disk_bytes = 0, major_faults = 0;
        void add(const Totals &o) {
            for (int p = 0; p < phases; ++p) ms[p] += o.ms[p];
            wall_ms += o.wall_ms; chunks += o.chunks; tokens += o.tokens; waves += o.waves; unique += o.unique;
            requested += o.requested; hits += o.hits; misses += o.misses; evictions += o.evictions;
            upload_bytes += o.upload_bytes; disk_bytes += o.disk_bytes; major_faults += o.major_faults;
        }
    };

    const bool on = debug_on("ds41_prof");
    Totals chunk, request;
    Clock::time_point chunk_start, last;
    ExpertCacheStats cache_before;
    uint64_t disk_before = 0, faults_before = 0;

    // bytes this process caused to be read from storage (page-cache misses of the mapped expert shards included)
    static uint64_t disk_read_bytes() {
        std::ifstream io("/proc/self/io");
        for (std::string key; io >> key;) {
            uint64_t value = 0;
            io >> value;
            if (key == "read_bytes:") return value;
        }
        return 0;
    }
    static uint64_t major_page_faults() {
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        return uint64_t(usage.ru_majflt);
    }
    static double ms_between(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    void begin_request() { request = {}; }
    void begin_chunk(const ExpertCacheStats &cache) {
        chunk = {};
        cache_before = cache;
        disk_before = disk_read_bytes();
        faults_before = major_page_faults();
        chunk_start = last = Clock::now();
    }
    // the caller synchronized its stream: the time since the previous lap goes to `phase`
    void lap(Phase phase) {
        const auto now = Clock::now();
        chunk.ms[phase] += ms_between(last, now);
        last = now;
    }
    void end_chunk(int rank, int index, int pos, int n, const ExpertCacheStats &cache) {
        chunk.wall_ms = ms_between(chunk_start, Clock::now());
        chunk.chunks = 1;
        chunk.tokens = uint64_t(n);
        chunk.hits = cache.hits - cache_before.hits;
        chunk.misses = cache.misses - cache_before.misses;
        chunk.evictions = cache.evictions - cache_before.evictions;
        chunk.upload_bytes = cache.transfer_bytes - cache_before.transfer_bytes;
        chunk.disk_bytes = disk_read_bytes() - disk_before;
        chunk.major_faults = major_page_faults() - faults_before;
        print(rank, ("chunk " + std::to_string(index) + " pos " + std::to_string(pos)).c_str(), chunk);
        request.add(chunk);
    }
    void end_request(int rank) const { print(rank, "request", request); }

    static void print(int rank, const char *what, const Totals &t) {
        std::string phases_text;
        for (int p = 0; p < phases; ++p) {
            char item[48];
            std::snprintf(item, sizeof item, " %s %.1f", names[p], t.ms[p]);
            phases_text += item;
        }
        std::fprintf(stderr,
                     "ds41_prof rank %d %s chunks %llu tokens %llu wall_ms %.1f |%s | waves %llu unique %llu requested %llu "
                     "hit %llu miss %llu evict %llu upload_MB %.1f disk_MB %.1f majflt %llu\n",
                     rank, what, (unsigned long long)t.chunks, (unsigned long long)t.tokens, t.wall_ms, phases_text.c_str(),
                     (unsigned long long)t.waves, (unsigned long long)t.unique, (unsigned long long)t.requested,
                     (unsigned long long)t.hits, (unsigned long long)t.misses, (unsigned long long)t.evictions,
                     double(t.upload_bytes) / 1e6, double(t.disk_bytes) / 1e6, (unsigned long long)t.major_faults);
    }
};

}  // namespace tqllm
