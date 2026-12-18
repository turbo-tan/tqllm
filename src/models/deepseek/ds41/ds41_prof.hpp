#pragma once
// TQLLM_DEBUG=ds41_prof: per prefill chunk and per request, the wall time split by phase (each phase ends with a stream
// synchronize, so the split costs a little speed while the key is on), the routed-expert bank traffic and this
// process's storage reads. Off: no synchronize, no counter reads.

#include "debug.hpp"
#include "host_expert_tier.hpp"
#include "tq3_expert_cache.hpp"

#if !defined(_WIN32)
#include <sys/resource.h>
#endif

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
        double ms[phases]{}, wall_ms = 0, tier_load_ms = 0, cpu_ms = 0;
        uint64_t chunks = 0, tokens = 0, waves = 0, unique = 0, requested = 0;
        uint64_t cpu_experts = 0, cpu_asgs = 0;
        uint64_t hits = 0, misses = 0, evictions = 0, upload_bytes = 0, disk_bytes = 0, major_faults = 0;
        uint64_t d2h_copies = 0, d2h_bytes = 0, d2h_skipped = 0;
        uint64_t tier_hits = 0, tier_misses = 0, tier_loads = 0, tier_evictions = 0, tier_fences = 0;
        uint64_t tier_stream_reads = 0, tier_res_blocks = 0, tier_act_blocks = 0, tier_usable_bytes = 0;
        uint64_t pswpin = 0, pswpout = 0;
        void add(const Totals &o) {
            for (int p = 0; p < phases; ++p) ms[p] += o.ms[p];
            wall_ms += o.wall_ms; tier_load_ms += o.tier_load_ms; cpu_ms += o.cpu_ms;
            chunks += o.chunks; tokens += o.tokens; waves += o.waves; unique += o.unique;
            requested += o.requested; cpu_experts += o.cpu_experts; cpu_asgs += o.cpu_asgs; hits += o.hits; misses += o.misses; evictions += o.evictions;
            upload_bytes += o.upload_bytes; disk_bytes += o.disk_bytes; major_faults += o.major_faults;
            d2h_copies += o.d2h_copies; d2h_bytes += o.d2h_bytes; d2h_skipped += o.d2h_skipped;
            tier_hits += o.tier_hits; tier_misses += o.tier_misses; tier_loads += o.tier_loads;
            tier_evictions += o.tier_evictions; tier_fences += o.tier_fences;
            tier_stream_reads += o.tier_stream_reads;
            tier_res_blocks = o.tier_res_blocks; tier_act_blocks = o.tier_act_blocks;
            tier_usable_bytes = o.tier_usable_bytes;
            pswpin += o.pswpin; pswpout += o.pswpout;
        }
    };

    const bool on = debug_on("ds41_prof");
    Totals chunk, request;
    Clock::time_point chunk_start, last;
    ExpertCacheStats cache_before;
    HostTierIndex::Stats tier_idx_before;
    HostExpertTier::Stats tier_before;
    uint64_t disk_before = 0, faults_before = 0, pswpin_before = 0, pswpout_before = 0;

    // bytes this process caused to be read from storage (page-cache misses of the mapped expert shards included)
    static uint64_t disk_read_bytes() {
#if defined(__linux__)
        std::ifstream io("/proc/self/io");
        for (std::string key; io >> key;) {
            uint64_t value = 0;
            io >> value;
            if (key == "read_bytes:") return value;
        }
#endif
        return 0;
    }
    static uint64_t major_page_faults() {
#if !defined(_WIN32)
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        return uint64_t(usage.ru_majflt);
#else
        return 0;
#endif
    }
    static void vmstat_swap(uint64_t &in_pages, uint64_t &out_pages) {
        in_pages = out_pages = 0;
#if defined(__linux__)
        std::ifstream vm("/proc/vmstat");
        for (std::string key; vm >> key;) {
            uint64_t value = 0;
            vm >> value;
            if (key == "pswpin") in_pages = value;
            else if (key == "pswpout") out_pages = value;
        }
#endif
    }
    static double ms_between(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    void begin_request() { request = {}; }
    void begin_chunk(const ExpertCacheStats &cache, const HostExpertTier *tier = nullptr) {
        chunk = {};
        cache_before = cache;
        tier_idx_before = tier ? tier->index_stats() : HostTierIndex::Stats{};
        tier_before = tier ? tier->stats() : HostExpertTier::Stats{};
        disk_before = disk_read_bytes();
        faults_before = major_page_faults();
        vmstat_swap(pswpin_before, pswpout_before);
        chunk_start = last = Clock::now();
    }
    // the caller synchronized its stream: the time since the previous lap goes to `phase`
    void lap(Phase phase) {
        const auto now = Clock::now();
        chunk.ms[phase] += ms_between(last, now);
        last = now;
    }
    void end_chunk(int rank, int index, int pos, int n, const ExpertCacheStats &cache,
                   const HostExpertTier *tier = nullptr) {
        chunk.wall_ms = ms_between(chunk_start, Clock::now());
        chunk.chunks = 1;
        chunk.tokens = uint64_t(n);
        chunk.hits = cache.hits - cache_before.hits;
        chunk.misses = cache.misses - cache_before.misses;
        chunk.evictions = cache.evictions - cache_before.evictions;
        chunk.upload_bytes = cache.transfer_bytes - cache_before.transfer_bytes;
        chunk.d2h_copies = cache.demote_copies - cache_before.demote_copies;
        chunk.d2h_bytes = cache.demote_bytes - cache_before.demote_bytes;
        chunk.d2h_skipped = cache.demote_skipped - cache_before.demote_skipped;
        if (tier) {
            const auto ti = tier->index_stats();
            const auto ts = tier->stats();
            chunk.tier_hits = ti.hits - tier_idx_before.hits;
            chunk.tier_misses = ti.misses - tier_idx_before.misses;
            chunk.tier_evictions = ti.evictions - tier_idx_before.evictions;
            chunk.tier_fences = ti.fences - tier_idx_before.fences;
            chunk.tier_loads = ts.loads - tier_before.loads;
            chunk.tier_stream_reads = ts.stream_reads - tier_before.stream_reads;
            chunk.tier_load_ms = ts.load_ms - tier_before.load_ms;
            chunk.tier_res_blocks = uint64_t(tier->resident());
            chunk.tier_act_blocks = uint64_t(tier->blocks());
            chunk.tier_usable_bytes = uint64_t(tier->usable_bytes());
        }
        chunk.disk_bytes = disk_read_bytes() - disk_before;
        chunk.major_faults = major_page_faults() - faults_before;
        uint64_t pin_now = 0, pout_now = 0;
        vmstat_swap(pin_now, pout_now);
        chunk.pswpin = pin_now >= pswpin_before ? pin_now - pswpin_before : 0;
        chunk.pswpout = pout_now >= pswpout_before ? pout_now - pswpout_before : 0;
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
                     "hit %llu miss %llu evict %llu upload_MB %.1f d2h_MB %.1f d2h_n %llu d2h_skip %llu "
                     "tier_hit %llu tier_miss %llu tier_load %llu tier_load_ms %.1f tier_evict %llu tier_fence %llu "
                     "tier_res %llu/%llu cpu_exp %llu cpu_asg %llu cpu_ms %.1f disk_MB %.1f majflt %llu swp_out %llu\n",
                     rank, what, (unsigned long long)t.chunks, (unsigned long long)t.tokens, t.wall_ms, phases_text.c_str(),
                     (unsigned long long)t.waves, (unsigned long long)t.unique, (unsigned long long)t.requested,
                     (unsigned long long)t.hits, (unsigned long long)t.misses, (unsigned long long)t.evictions,
                     double(t.upload_bytes) / 1e6, double(t.d2h_bytes) / 1e6,
                     (unsigned long long)t.d2h_copies, (unsigned long long)t.d2h_skipped,
                     (unsigned long long)t.tier_hits, (unsigned long long)t.tier_misses,
                     (unsigned long long)t.tier_loads, t.tier_load_ms,
                     (unsigned long long)t.tier_evictions, (unsigned long long)t.tier_fences,
                     (unsigned long long)t.tier_res_blocks, (unsigned long long)t.tier_act_blocks,
                     (unsigned long long)t.cpu_experts, (unsigned long long)t.cpu_asgs, t.cpu_ms,
                     double(t.disk_bytes) / 1e6, (unsigned long long)t.major_faults,
                     (unsigned long long)t.pswpout);
    }
};

// TQLLM_DEBUG=ds41_tier: zero-sync per-request tier/NVMe summary (prefill, decode, total).
// Never calls cudaStreamSynchronize and never disables CUDA graphs.
struct Ds41TierLog {
    const bool on = debug_on("ds41_tier");
    struct Snap {
        Ds41Prof::Clock::time_point t{};
        ExpertCacheStats cache{};
        HostTierIndex::Stats tier_idx{};
        HostExpertTier::Stats tier{};
        uint64_t disk_bytes = 0;
        uint64_t major_faults = 0;
    };
    bool active = false;
    bool prefill_logged = false;
    size_t prompt_tokens = 0;
    Snap req0{};
    Snap phase0{};

    static Snap capture(const ExpertCacheStats &cache, const HostExpertTier *tier) {
        Snap s{};
        s.t = Ds41Prof::Clock::now();
        s.cache = cache;
        if (tier) {
            s.tier_idx = tier->index_stats();
            s.tier = tier->stats();
        }
        s.disk_bytes = Ds41Prof::disk_read_bytes();
        s.major_faults = Ds41Prof::major_page_faults();
        return s;
    }

    void begin_request(size_t n_prompt, const ExpertCacheStats &cache, HostExpertTier *tier) {
        if (!on) return;
        if (tier) {
            tier->set_track_unique_reads(true);
            tier->reset_unique_reads(/*reset_request=*/true);
        }
        prompt_tokens = n_prompt;
        req0 = capture(cache, tier);
        phase0 = req0;
        active = true;
        prefill_logged = false;
    }

    void end_prefill(int rank, const ExpertCacheStats &cache, HostExpertTier *tier) {
        if (!on || !active || prefill_logged) return;
        const Snap now = capture(cache, tier);
        const auto uniq = tier ? tier->unique_read_stats() : HostExpertTier::UniqueReadStats{};
        print(rank, "prefill", 0, prompt_tokens, 0, phase0, now, tier, uniq.phase_unique, uniq.phase_bytes);
        if (tier) tier->reset_unique_reads(/*reset_request=*/false);
        phase0 = now;
        prefill_logged = true;
    }

    void end_request(int rank, uint64_t steps, size_t gen_tokens, const ExpertCacheStats &cache,
                     const HostExpertTier *tier) {
        if (!on || !active) return;
        const Snap now = capture(cache, tier);
        const auto uniq = tier ? tier->unique_read_stats() : HostExpertTier::UniqueReadStats{};
        if (prefill_logged) {
            print(rank, "decode", steps, prompt_tokens, gen_tokens, phase0, now, tier, uniq.phase_unique, uniq.phase_bytes);
        }
        print(rank, "request", steps, prompt_tokens, gen_tokens, req0, now, tier, uniq.req_unique, uniq.req_bytes);
        active = false;
    }

    static void print(int rank, const char *phase, uint64_t steps, size_t tok, size_t gen,
                      const Snap &a, const Snap &b, const HostExpertTier *tier,
                      uint64_t uniq_reads, uint64_t uniq_bytes) {
        const double ms = Ds41Prof::ms_between(a.t, b.t);
        const uint64_t v_hit = b.cache.hits - a.cache.hits;
        const uint64_t v_miss = b.cache.misses - a.cache.misses;
        const uint64_t v_ev = b.cache.evictions - a.cache.evictions;
        const uint64_t up_b = b.cache.transfer_bytes - a.cache.transfer_bytes;
        const uint64_t d2h_b = b.cache.demote_bytes - a.cache.demote_bytes;
        const uint64_t t_hit = b.tier_idx.hits - a.tier_idx.hits;
        const uint64_t t_miss = b.tier_idx.misses - a.tier_idx.misses;
        const uint64_t t_ev = b.tier_idx.evictions - a.tier_idx.evictions;
        const uint64_t t_byp = b.tier_idx.bypassed - a.tier_idx.bypassed;
        const uint64_t t_load = b.tier.loads - a.tier.loads;
        const uint64_t t_stream = b.tier.stream_reads - a.tier.stream_reads;
        const uint64_t t_load_b = b.tier.load_bytes - a.tier.load_bytes;
        const uint64_t t_stream_b = b.tier.stream_read_bytes - a.tier.stream_read_bytes;
        const uint64_t t_res = tier ? uint64_t(tier->resident()) : 0u;
        const uint64_t t_act = tier ? uint64_t(tier->blocks()) : 0u;
        const uint64_t disk_b = b.disk_bytes >= a.disk_bytes ? (b.disk_bytes - a.disk_bytes) : 0u;
        const uint64_t maj = b.major_faults >= a.major_faults ? (b.major_faults - a.major_faults) : 0u;
        std::fprintf(stderr,
                     "ds41_tier rank %d %s tok %zu gen %zu steps %llu wall_ms %.1f "
                     "vram_hit %llu vram_miss %llu vram_ev %llu up_MB %.1f d2h_MB %.1f "
                     "tier_hit %llu tier_miss %llu tier_load %llu tier_stream %llu "
                     "tier_uniq %llu tier_uniq_MB %.1f tier_load_MB %.1f tier_stream_MB %.1f "
                     "tier_ev %llu tier_byp %llu tier_res %llu/%llu disk_MB %.1f majflt %llu\n",
                     rank, phase, tok, gen, (unsigned long long)steps, ms,
                     (unsigned long long)v_hit, (unsigned long long)v_miss, (unsigned long long)v_ev,
                     double(up_b) / 1e6, double(d2h_b) / 1e6,
                     (unsigned long long)t_hit, (unsigned long long)t_miss,
                     (unsigned long long)t_load, (unsigned long long)t_stream,
                     (unsigned long long)uniq_reads, double(uniq_bytes) / 1e6,
                     double(t_load_b) / 1e6, double(t_stream_b) / 1e6,
                     (unsigned long long)t_ev, (unsigned long long)t_byp,
                     (unsigned long long)t_res, (unsigned long long)t_act,
                     double(disk_b) / 1e6, (unsigned long long)maj);
    }
};

}  // namespace tqllm
