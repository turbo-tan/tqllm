// What must hold for any card, prompt and conversation, checked on many random cases with a fixed seed (no CUDA). Every
// expected value comes from a mock that counts the memory itself: pages mapped one by one, banks released and rebuilt,
// kernel text written from known numbers. A test that repeats the formula it checks cannot fail and does not belong here.
#include "core/device_free.hpp"
#include "models/qwen/qwen4exp/memory_plan.hpp"
#include "models/qwen/qwen4exp/prefill_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;
using namespace tqllm::flashnext;

namespace {
constexpr size_t MB = size_t(1) << 20;
int fails = 0, shown = 0;
const char * part = "";
void check(bool ok, const char * what, long at = -1) {
    if (ok) return;
    ++fails;
    if (++shown <= 20) std::printf("FAIL %s: %s (case %ld)\n", part, what, at);
}
struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t seed) : g(seed) {}
    size_t in(size_t lo, size_t hi) { return lo + size_t(g() % (hi - lo + 1)); }  // both ends included
    bool one_in(size_t n) { return g() % n == 0; }
    template <class T> T of(std::initializer_list<T> v) { return *(v.begin() + long(g() % v.size())); }
};

// ---- a prompt's plan ----

PrefillShape random_shape(Rng & r) {
    PrefillShape s;
    s.hidden = r.of({1024, 2048, 2560, 4096}); s.hc = r.of({1, 2, 4}); s.expert_ff = r.of({512, 640, 1024});
    s.topk = r.of({4, 8, 10}); s.experts = r.of({128, 256, 512}); s.layers = int(r.in(24, 64));
    s.expert_block_bytes = r.in(300 * 1024, 6 * MB); s.wide_bf16 = r.one_in(2);
    return s;
}
PrefillTuning random_tuning(Rng & r) {
    PrefillTuning t;
    t.chunk = int(r.in(1, 32)) * 1024; t.sub = r.of({512, 1024, 2048}); t.stage = r.of({32, 64, 192});
    t.arena_bytes = r.in(0, 3800) * MB; t.dense_cache_bytes = r.in(0, 600) * MB; t.workspace_bytes = r.in(256, 1024) * MB;
    t.mtp_bank_bytes = r.in(0, 700) * MB; t.context_bytes = r.in(0, 6000) * MB;
    t.policy.all_experts_resident = r.one_in(3); t.policy.mtp_bank_resident = r.one_in(2);
    t.policy.kv_inline_single_chunk = r.one_in(2); t.policy.one_pass_max = r.one_in(2) ? 2048 : 0;
    // what an earlier request left on the card, also when this one needs less of it
    t.policy.arena_now = r.one_in(2) ? r.in(0, 6000) * MB : 0; t.policy.staging_now = r.one_in(2) ? r.in(0, 3000) * MB : 0;
    return t;
}

void plan_follows_memory_and_length() {
    part = "prefill_plan";
    Rng r(1);
    for (long i = 0; i < 60000; ++i) {
        const auto s = random_shape(r); const auto t = random_tuning(r);
        const int tokens = int(r.in(1, r.one_in(2) ? 4000 : 1000000));
        const size_t free = r.in(0, 24000) * MB, more = free + r.in(0, 4000) * MB;
        const auto p = prefill_plan(s, t, tokens, free);
        // the largest of these cases is far below a terabyte: a difference that went below zero is not
        check(p.need < size_t(1) << 40 && p.release <= p.need && p.chunk.total() < size_t(1) << 40, "a size below zero wrapped", i);
        // held together while the layers run: the K/V, the kernels' own scratch, the chunk's residual rows
        const size_t rows = size_t(std::min(tokens, t.chunk)) * size_t(s.hidden) * size_t(s.hc) * sizeof(float);
        check(p.need >= t.context_bytes + t.workspace_bytes + rows, "the plan holds less than buffers that live at the same time", i);
        const auto q = prefill_plan(s, t, tokens, more);
        check(q.release <= p.release && q.need <= p.need, "more free memory asks for more banks", i);
        const auto longer = prefill_plan(s, t, tokens + int(r.in(1, 3000)), free);
        check(longer.need >= p.need, "a longer prompt needs less memory", i);
    }
}

void chosen_chunk_fits() {
    part = "prefill_choice";
    Rng r(2);
    long fit = 0;
    for (long i = 0; i < 20000; ++i) {
        const auto s = random_shape(r); auto base = random_tuning(r);
        base.policy.arena_now = base.policy.staging_now = 0;
        const int heads_n = r.of({8, 16, 32});
        const auto tune = [&](int chunk, int block) {
            auto t = base; t.chunk = chunk; t.sub = std::min(2048, block);
            t.arena_bytes = prefill_arena_req(3800 * MB, chunk, block, heads_n);
            return t;
        };
        const int tokens = int(r.in(1, 200000)), chunk0 = r.of({8192, 16384, 32768}), block0 = r.of({512, 1024, 2048});
        const size_t room = r.in(1000, 24000) * MB, mtp = r.in(0, 700) * MB, heads = r.one_in(2) ? r.in(100, 900) * MB : 0;
        const auto c = prefill_choice(s, tune, tokens, room, mtp, heads, chunk0, block0, 2048, r.one_in(2));
        const auto need = [&](int chunk, int block) { return prefill_plan(s, tune(chunk, block), tokens, 0).need; };
        const auto have = [&](int chunk) { return room + (tokens > chunk ? mtp : 0); };
        if (c.park_heads) {
            check(heads && tokens <= c.chunk && need(c.chunk, c.block) <= room + heads, "the heads are parked and the prompt still does not fit", i);
            continue;
        }
        const bool fits = need(c.chunk, c.block) <= have(c.chunk);
        fit += fits;
        check(fits || need(2048, std::min(512, block0)) > have(2048), "a chunk that does not fit was chosen although the smallest one does", i);
        if (fits) check(c.need == need(c.chunk, c.block), "the need given is not the chosen chunk's", i);
    }
    check(fit > 2000, "too few cases with a chunk that fits");
}

// ---- banks lent to a prompt ----

// a card whose banks free up to 2 % less than they claim (allocator rounding)
struct Card {
    size_t free = 0;
    std::vector<size_t> claims, real;
    std::vector<char> present;
    std::vector<int> lru, released;
    std::vector<size_t> free_before;  // at each release
    int fail_after = -1;              // refills until one runs out of memory
    size_t outside = 0;               // kept conversations' K/V, which can move to the host
    BankLedger::Ops ops() {
        BankLedger::Ops o;
        o.lru_layers = [this] { std::vector<int> v; for (int l : lru) if (present[size_t(l)]) v.push_back(l); return v; };
        o.bank_bytes = [this](int l) { return claims[size_t(l)]; };
        o.release = [this](int l) {
            if (!present[size_t(l)]) throw std::logic_error("released twice");
            free_before.push_back(free); released.push_back(l);
            present[size_t(l)] = 0; free += real[size_t(l)];
        };
        o.refill = [this](int l) {
            if (present[size_t(l)]) throw std::logic_error("rebuilt twice");
            if (fail_after == 0 || free < real[size_t(l)]) throw std::runtime_error("out of memory");
            if (fail_after > 0) --fail_after;
            present[size_t(l)] = 1; free -= real[size_t(l)];
            return true;
        };
        o.free_bytes = [this] { return free; };
        o.make_room = [this](size_t want) {
            check(missing().size() == present.size(), "kept conversations leave the card before the last bank is lent");
            const size_t n = std::min(want, outside); outside -= n; free += n;
        };
        return o;
    }
    std::vector<int> missing() const {
        std::vector<int> v; for (size_t l = 0; l < present.size(); ++l) if (!present[l]) v.push_back(int(l)); return v;
    }
    size_t banks() const { size_t n = 0; for (size_t l = 0; l < present.size(); ++l) if (present[l]) n += real[l]; return n; }
};

void lent_banks_make_the_room_and_come_back() {
    part = "BankLedger";
    Rng r(3);
    long taken = 0, refused = 0, overlapped = 0;
    for (long i = 0; i < 30000; ++i) {
        Card c;
        const size_t layers = r.in(1, 48);
        for (size_t l = 0; l < layers; ++l) {
            c.claims.push_back(r.in(20 * MB, 700 * MB)); c.real.push_back(c.claims[l] - c.claims[l] / 1000 * r.in(0, 20));
            c.present.push_back(1); c.lru.push_back(int(l));
        }
        std::shuffle(c.lru.begin(), c.lru.end(), r.g);
        c.free = r.in(0, 3000) * MB + r.in(0, MB);
        c.outside = r.one_in(2) ? r.in(0, 900 * MB) : 0;
        BankLedger ledger(c.ops());
        for (int request = 0; request < 3; ++request) {
            const size_t free0 = c.free, whole = c.free + c.banks() + c.outside;
            const size_t need = r.one_in(4) ? whole + r.in(0, 40 * MB) - std::min(whole, 20 * MB) : r.in(0, whole);
            const size_t spare = r.one_in(2) ? 384 * MB : 0;
            const auto gone = c.missing();
            c.released.clear(); c.free_before.clear();
            bool ok = true;
            try { (void) ledger.borrow(need > free0 ? need - free0 : 0, BorrowMode::Auto, 0, need, gone, spare); }
            catch (const std::runtime_error &) { ok = false; }
            check(ok == (need <= whole), ok ? "a prompt is let in that the whole card cannot hold" : "a prompt is refused that fits with every bank lent", i);
            for (size_t f : c.free_before) check(f < need + spare, "a bank is lent although the plan and its spare fit already", i);
            for (size_t k = 1; k < c.released.size(); ++k)
                check(std::find(c.lru.begin(), c.lru.end(), c.released[k - 1]) < std::find(c.lru.begin(), c.lru.end(), c.released[k]),
                      "a more recently used bank goes first", i);
            if (!ok) { ++refused; continue; }
            ++taken;
            check(c.free >= need, "a prompt starts without the memory its plan names", i);
            c.free -= need;  // the prompt's buffers
            ledger.buffers_released();
            size_t catch_up = r.in(0, need);  // what the layer after the trunk keeps
            c.free += need - catch_up;
            if (r.one_in(2)) {
                // banks come back beside the catch-up, which has not allocated yet
                c.free += catch_up;
                const int back = ledger.refill(catch_up);
                check(!back || c.free >= catch_up, "banks came back into the memory the catch-up needs", i);
                overlapped += back > 0 && !c.missing().empty();
            } else c.free += catch_up;
            c.fail_after = r.one_in(4) ? int(r.in(0, 3)) : -1;
            const bool cut = c.fail_after >= 0;
            ledger.refill();
            c.fail_after = -1;
            check(ledger.state() == BankLedger::State::Refilled, "a request is not closed after its refill", i);
            check(c.free + c.banks() + c.outside == whole, "memory is lost", i);
            if (!cut) check(c.missing().empty(), "a bank does not come back although its memory is free", i);
        }
    }
    check(taken > 25000 && refused > 2500 && overlapped > 500, "the cases cover prompts taken, prompts refused and refills in two steps");
}

void slots_stay_inside_the_memory() {
    part = "expert slots";
    Rng r(4);
    for (long i = 0; i < 10000; ++i) {
        const size_t layers = r.in(1, 48); const int experts = r.of({64, 128, 256}), topk = r.of({4, 8, 10});
        std::vector<size_t> slot; std::vector<double> spread; size_t row = 0, widest = 0;
        for (size_t l = 0; l < layers; ++l) {
            slot.push_back(r.one_in(12) ? 0 : r.in(300 * 1024, 6 * MB)); spread.push_back(double(r.in(0, 300)));
            row += slot[l]; widest = std::max(widest, slot[l]);
        }
        const auto held = [&](const std::vector<int> & n) { size_t b = 0; for (size_t l = 0; l < layers; ++l) b += size_t(n[l]) * slot[l]; return b; };
        const size_t free = widest + r.in(0, 20000) * MB, keep = r.in(0, 3000) * MB;
        const int even = auto_expert_slots(free, keep, row, experts);
        check(even >= 1 && even <= experts, "slots=auto outside 1 to every expert", i);
        if (even > 1 && row) check(held(std::vector<int>(layers, even)) + keep <= free, "slots=auto takes memory the context keeps", i);
        if (even < experts) check(held(std::vector<int>(layers, even + 1)) + keep > free, "slots=auto leaves a whole slot per layer unused", i);

        const auto p = expert_layer_slots(free, slot, spread, topk, experts);
        check(held(p.slots) <= free && held(p.slots) == p.bytes, "the slots per layer take more than the budget", i);
        for (size_t l = 0; l < layers; ++l) {
            check(p.slots[l] <= experts && (slot[l] || !p.slots[l]), "slots for a layer without experts, or more than it has", i);
            if (p.fits && slot[l]) check(p.slots[l] >= topk, "a layer below the experts one token needs, and the plan says it fits", i);
            if (p.fits && slot[l] && p.slots[l] < experts) check(p.bytes + slot[l] > free, "a slot that fits is not used", i);
        }

        std::vector<int> caps, floor;
        for (size_t l = 0; l < layers; ++l) { floor.push_back(int(r.in(1, size_t(topk)))); caps.push_back(int(r.in(size_t(floor[l]), size_t(experts)))); }
        const size_t want = r.in(0, held(caps) + 100 * MB);
        const auto down = shrink_caps(caps, floor, slot, want), filled = shrink_waterfill_caps(caps, floor, slot, want);
        for (const auto * n : {&down, &filled}) {
            bool at_floor = true;
            for (size_t l = 0; l < layers; ++l) {
                check((*n)[l] >= floor[l] && (*n)[l] <= caps[l], "a bank shrinks below its floor or grows", i);
                at_floor &= (*n)[l] == floor[l] || !slot[l];
            }
            const size_t freed = held(caps) - held(*n);
            check(freed >= want || at_floor, "the banks could give what a request asked for and did not", i);
            check(freed < want + widest || !want, "the banks give a whole slot too much", i);
        }
    }
}

// ---- K/V pages ----

// One K or V buffer: whole pages, each on the device or on the host (KvBuf in fn_state.hpp, without the copies).
struct Pages {
    size_t row, page, cap, share;  // share: device bytes, whole pages
    std::vector<uint8_t> host;
    Pages(size_t row_, size_t page_, size_t cap_, size_t share_rows)
        : row(row_), page(page_), cap(cap_), share((std::min(cap_, share_rows) * row_ + page_ - 1) / page_ * page_), host((cap_ * row_ + page_ - 1) / page_, 1) {}
    size_t bytes() const { return cap * row; }
    size_t device() const { return size_t(std::count(host.begin(), host.end(), uint8_t(0))) * page; }
    size_t end(size_t rows) const { return std::min(host.size(), (rows * row + page - 1) / page); }
    // rows [from, to) are written next: their pages come to the device while the share holds them, then in place of older ones
    void write(size_t from, size_t to, size_t & free) {
        const size_t first = from * row / page;
        for (size_t i = first; i < end(to); ++i) {
            if (!host[i]) continue;
            if (device() + page > share) {
                size_t old = 0; while (old < first && host[old]) ++old;
                if (old >= first) return;
                host[old] = 1; free += page;
            }
            if (free < page) return;
            host[i] = 0; free -= page;
        }
    }
};

void planned_rows_fit_as_pages() {
    part = "kv_plan_device_rows";
    Rng r(5);
    long between = 0;
    for (long i = 0; i < 30000; ++i) {
        const size_t page = 2 * MB, want = r.in(1, 262144), share = r.in(0, 98304), n = r.in(1, 24);
        std::vector<KvHeld> bufs; size_t round = 0;
        for (size_t b = 0; b < n; ++b) {
            const size_t row = r.of<size_t>({256, 512, 544, 1024, 1088, 2048});
            bufs.push_back({row, r.in(0, (std::max(want, share) * row) / page) * page});
            round += page;
        }
        const auto growth = [&](size_t rows) {  // whole pages to map until every buffer holds `rows`
            size_t g = 0;
            for (const auto & b : bufs) for (size_t at = b.device_bytes; at < rows * b.row_bytes; at += page) g += page;
            return g;
        };
        const size_t spare = r.in(0, growth(want) + 64 * MB);
        const size_t got = kv_plan_device_rows(want, share, spare, bufs, round);
        check(got <= want && got >= std::min(want, share), "rows outside the request, or below the share the plan counted", i);
        if (got > share) { ++between; check(growth(got) <= spare, "the rows' pages take more than the room they were planned in", i); }
        if (got < want && got >= share) check(growth(got + 1) + round > spare, "room for more rows is left unused", i);
        check(kv_plan_device_rows(want, share, spare + r.in(0, 100 * MB), bufs, round) >= got, "more room keeps fewer rows", i);
    }
    check(between > 5000, "too few cases with rows past the share");
}

// Any mix of pages (a conversation read back from disk, a move cut short): the written ones on the host, counted one by one.
void written_host_pages_are_counted() {
    part = "kv_written_host_bytes";
    Rng r(8);
    for (long i = 0; i < 20000; ++i) {
        Pages b(r.of<size_t>({256, 544, 1024, 2048}), 2 * MB, r.in(1, 100000), 0);
        for (auto & h : b.host) h = uint8_t(r.in(0, 1));
        const size_t rows = r.in(0, b.cap);
        size_t want = 0;
        for (size_t p = 0; p < b.host.size() && p * b.page < rows * b.row; ++p) want += b.host[p] ? b.page : 0;
        check(kv_written_host_bytes(b.host, b.page, b.bytes(), b.cap, rows) == want, "not the pages that hold a written row", i);
    }
}

// One chat that grows turn by turn (#398: at 122K tokens on a 16 GB card more old K/V came back to the device than the plan had
// counted, and the prompt's own buffers ran out of memory).
void growing_chat_moves_what_was_counted() {
    part = "K/V of a growing chat";
    Rng r(6);
    long turns = 0, came_back = 0, partly = 0;
    for (long i = 0; i < 1500; ++i) {
        const size_t page = 2 * MB, cap = r.in(32768, 262144), keep = r.of<size_t>({4096, 16384, 32768});
        const size_t share = kv_device_rows(keep) + (r.one_in(2) ? 0 : r.in(0, 65536));  // never less: fn_state.hpp kv_init_device_rows
        const size_t row_k = r.of<size_t>({512, 1024, 544}), row_v = r.of<size_t>({512, 1024, 288}), layers = r.in(1, 12);
        std::vector<Pages> bufs;
        for (size_t l = 0; l < layers; ++l) { bufs.emplace_back(row_k, page, cap, share); bufs.emplace_back(row_v, page, cap, share); }
        bufs.emplace_back(1024, page, cap, share); bufs.emplace_back(1024, page, cap, share);  // the MTP layer keeps BF16 rows
        size_t len = 0;
        while (len + 300 < cap) {
            const size_t end = std::min(cap, len + r.in(256, r.one_in(3) ? size_t(kPrefillChunkMax) : 12000));  // one chunk
            // the plan's side: what the engine counts from the pages it sees
            size_t counted = 0, all = 0, fresh = 0, written = 0;
            for (const auto & b : bufs) {
                counted += kv_prefill_host_promote_bytes(b.host, page, b.bytes(), cap, len, end, b.device(), b.share, true);
                const auto kb = kv_back(b.host, page, b.bytes(), cap, len, end, b.device(), b.share);
                all += kb.all(); fresh += kb.fresh;
                written += kv_written_host_bytes(b.host, page, b.bytes(), cap, len);
            }
            const size_t buffers = r.in(600, 6000) * MB, workspace = r.in(256, 600) * MB;  // the prompt's own, beside the K/V
            const size_t card = buffers + counted + r.in(0, all + 64 * MB);                 // free memory with every bank lent
            counted = kv_back_counted(counted, all, buffers + counted, card);
            const size_t need = buffers + counted;
            const size_t back = kv_back_written(written, counted, all, fresh);
            const size_t keep_free = kv_to_device_keep_free(need, back, workspace);
            // the card's side: the plan's bytes are free (and part of one bank more), then pages move
            size_t free = std::min(card, need + r.in(0, 300) * MB);
            const size_t before = free;
            for (auto & b : bufs)
                for (size_t p = b.end(len); p-- > 0;) {
                    if (!b.host[p]) continue;
                    if (free <= keep_free || free < page) break;
                    b.host[p] = 0; free -= page;
                }
            if (card >= buffers + all)
                for (const auto & b : bufs)
                    check(std::none_of(b.host.begin(), b.host.begin() + long(b.end(len)), [](uint8_t h) { return h != 0; }),
                          "old rows stay on the host although the card has room for all of them", i);
            came_back += free < before; partly += counted < all;
            for (auto & b : bufs) b.write(len, end, free);
            // kv_to_device looks at the free memory before it moves a page, so it may pass its mark by part of one
            check(free + page >= buffers, "the K/V took memory the prompt's own buffers were promised", i);
            ++turns;
            len = std::min(cap, end + r.in(1, 1000));  // the reply; older rows then leave the device
            size_t room = size_t(64) << 30;
            for (auto & b : bufs) {
                b.write(end, len, room);
                if (kv_host_moves(len, keep, 1)) for (size_t p = 0; p < (len - keep) * b.row / page; ++p) b.host[p] = 1;
                check(kv_host_is_prefix(b.host, b.end(len)), "old rows on the device below newer ones on the host", i);
            }
        }
    }
    check(turns > 5000 && came_back > 2500 && partly > 1000, "too few turns that bring K/V back");
}

// ---- room for the next chunk of a prompt the device does not hold, resumed turns included ----

void next_chunk_gets_its_room() {
    part = "kv_chunk_room_pages";
    Rng r(13);
    long resumed = 0, tails = 0, short_only_tail = 0;
    for (long i = 0; i < 40000; ++i) {
        const size_t page = 2 * MB, row = 1024, per = page / row, cap_pages = r.in(40, 128), n = r.in(2, 24);
        const size_t written = r.in(per, (cap_pages - 2) * per), end = std::min(cap_pages * per, written + r.in(1, 24576));
        const size_t w = (written + per - 1) / per;
        const size_t host = r.one_in(3) ? 0 : r.in(0, w - 1);                           // the old pages a kept turn left on the host
        std::vector<uint8_t> p(cap_pages, 1);
        for (size_t k = host; k < std::min(cap_pages, w + r.in(0, 40)); ++k) p[k] = 0;  // the written rest, then the share's unwritten pages
        const size_t dev0 = size_t(std::count(p.begin(), p.end(), uint8_t(0)));
        const std::vector<KvHeld> bufs(n, KvHeld{row, dev0 * page, page});
        const size_t headroom = r.in(64, 1024) * MB, free = r.in(0, 2 * headroom);
        const size_t dev_rows = kv_chunk_device_rows(cap_pages * per, bufs, free, headroom);
        const auto give = kv_chunk_room_pages(p, written, end, dev_rows, row, page);
        for (size_t k = 0; k < give.front; ++k) p[k] = 1;
        size_t left = give.tail;
        for (size_t k = cap_pages; k-- > 0 && left;) if (!p[k]) { check(k >= (end + per - 1) / per, "a page the next chunk writes goes back", i); p[k] = 1; --left; }
        const size_t before_chunk = size_t(std::count(p.begin(), p.end(), uint8_t(0)));
        for (size_t k = w; k < (end + per - 1) / per; ++k) p[k] = 0;                    // the next chunk maps its rows
        const size_t dev1 = size_t(std::count(p.begin(), p.end(), uint8_t(0)));
        check(kv_host_is_prefix(p, (end + per - 1) / per), "a host page after a device one", i);
        const bool gave_all = give.front >= written / per && std::count(p.begin() + long((end + per - 1) / per), p.end(), uint8_t(0)) == 0;
        check(gave_all || free + n * dev0 * page >= headroom + n * dev1 * page, "the kernels' memory is short although pages could go back", i);
        if (free >= headroom + n * page && dev0 >= (end + per - 1) / per) check(before_chunk == dev0, "pages go back although the memory is there", i);
        resumed += host > 0; tails += give.tail > 0; short_only_tail += give.tail > 0 && give.front <= host;
    }
    check(resumed > 20000 && tails > 5000 && short_only_tail > 1000, "too few resumed turns with unwritten pages");
}

// ---- banks after a long prompt, one or more sequences ----

// The refill's rules on a card that counts its own memory: banks lent to a prompt, less memory than they had (the K/V it
// left), the refill, then decode steps that read every layer and build a missing bank by dropping another.
void banks_come_back_beside_the_reserve() {
    part = "bank sizes";
    Rng r(11);
    const int topk = 10, experts = 256;
    const size_t slack = 48 * kExpertBankMaxPadding;
    long shrunk = 0, several = 0, short_of_floors = 0;
    for (long i = 0; i < 20000; ++i) {
        const int sequences = int(r.in(1, 4)), drafts = int(r.in(0, 5)), layers = int(r.in(24, 48));
        const bool small = r.one_in(2);
        const size_t slot = r.in(800, 4000) * 1024, keep = lent_refill_keep_bytes(small, size_t(sequences), 128, experts, false);
        std::vector<int> planned; for (int l = 0; l < layers; ++l) planned.push_back(int(r.in(100, 250)));
        const int fewest = *std::min_element(planned.begin(), planned.end());
        const int least = bank_floor_slots(sequences, drafts, topk, fewest, experts);
        const LayerBankBytes own{slot, nullptr};
        size_t whole = 0, lowest = 0;
        for (int p : planned) { whole += own.at(p) + kExpertBankMaxPadding; lowest += own.at(std::min(p, least)) + kExpertBankMaxPadding; }
        // the K/V the prompt left takes up to two thirds of the banks' memory
        size_t free = keep + whole - r.in(0, whole * 2 / 3);
        const size_t start = free;
        const bool every_floor_fits = free >= keep + lowest + slack;  // else some layers stay without a bank, the keep holds all the same
        std::vector<int> bank(planned.size(), 0);
        for (int l = 0; l < layers; ++l) {
            if (small && free < bank_tier_keep_bytes(true, false)) break;  // BankLedger::refill with refill_borrowed's keep
            int slots = planned[size_t(l)];
            if (slot_tiers(false)) {
                std::vector<LayerBankBytes> open(size_t(layers - l), own);
                const size_t margin = keep + open.size() * kExpertBankMaxPadding;
                slots = shared_bank_slots(own, open, 0, free > margin ? free - margin : 0, std::min(least, slots), slots, false);
            }
            if (!can_refill_lent_bytes(free, own.at(slots), keep)) continue;  // refill_layer_bank
            bank[size_t(l)] = slots; free -= own.at(slots) + kExpertBankMaxPadding;
        }
        check(free + slack >= std::min(start, bank_tier_keep_bytes(small, false)), "the refill leaves less than its keep", i);
        if (!every_floor_fits) { ++short_of_floors; continue; }
        int drops = 0;
        for (int step = 0; step < 3; ++step) for (int l = 0; l < layers; ++l) {
            if (bank[size_t(l)]) continue;
            const size_t need = own.at(planned[size_t(l)]) + kExpertBankMaxPadding;
            for (int v = (l + layers - 1) % layers; free < need && v != l; v = (v + layers - 1) % layers)
                if (bank[size_t(v)]) { free += own.at(bank[size_t(v)]) + kExpertBankMaxPadding; bank[size_t(v)] = 0; ++drops; }
            bank[size_t(l)] = planned[size_t(l)]; free -= need;
        }
        check(!drops, "decode drops a bank to build another although smaller banks hold every layer", i);
        check(free + slack >= keep, "decode takes the memory the refill kept", i);
        // the largest step of the running sequences, all their experts different, fits every bank
        const int d = sequences > 1 ? batch_drafts(sequences, drafts, topk, fewest, experts) : drafts;
        for (int b : bank) check(d < 0 || sequences * (d + 1) * topk <= b, "a step does not fit a bank the refill made smaller", i);
        shrunk += std::count_if(bank.begin(), bank.end(), [&](int b) { return b < fewest; }) > 0; several += sequences > 1;
    }
    check(shrunk > 100 && several > 5000 && short_of_floors > 1000, "too few cases with smaller banks, several sequences, or less room than every floor needs");
}

// ---- the rows of a step against the banks it finds ----

// F39: a step whose distinct experts do not fit one bank takes the waves path, and its text can differ. The step is chosen
// first; then a missing bank is built with whatever is free, down to its floor. Every row routes to other experts here.
void steps_fit_the_banks_they_find() {
    part = "step rows";
    Rng r(12);
    const int experts = 256;
    long copies = 0, below_floor = 0, full = 0, missing = 0, blocks = 0;
    for (long i = 0; i < 40000; ++i) {
        const int sequences = int(r.in(2, 16)), topk = r.one_in(2) ? 8 : 10, drafts = int(r.in(0, 7)), layers = int(r.in(2, 8));
        const int block = r.one_in(4) ? 16 : 0;  // DFlash2
        const bool every_expert = r.one_in(4);
        std::vector<int> planned; for (int l = 0; l < layers; ++l) planned.push_back(every_expert ? experts : int(r.in(60, 255)));
        const int smallest = *std::min_element(planned.begin(), planned.end());
        const int least = bank_floor_slots(sequences, drafts, topk, smallest, experts, block);
        std::vector<int> cap = planned; std::vector<char> has(size_t(layers), 1);
        const bool lent = r.one_in(2), kv = r.one_in(3);  // banks lent to a prompt; slots given to another request's K/V
        for (int l = 0; l < layers; ++l) {
            if (kv) cap[size_t(l)] = std::max(sequences * topk, cap[size_t(l)] - int(r.in(0, 250)));
            if (cap[size_t(l)] < planned[size_t(l)] && cap[size_t(l)] < least) ++below_floor;
            if (lent && r.one_in(3)) has[size_t(l)] = 0;
        }
        const bool every = std::count(has.begin(), has.end(), 0) == 0;
        int fewest = experts;
        for (int l = 0; l < layers; ++l) fewest = std::min(fewest, least_bank_slots(every, cap[size_t(l)], std::min(least, planned[size_t(l)]), 0, experts));
        // one active sequence: its drafts, an 8-row copy, or a DFlash2 block; several: the batched step
        const int active = r.one_in(2) ? 1 : int(r.in(2, sequences));
        int d;
        if (active == 1) {
            const int offered = block ? int(r.in(1, block - 1)) : copy_window(int(r.in(0, 15)), drafts, 1.f, true);
            d = solo_drafts_held(offered, drafts, topk, fewest, experts);
            check(d <= offered && (offered == 0 || d >= 1 || fewest < 2 * topk), "a step alone drafts nothing although the banks hold two rows", i);
            copies += !block && offered == kCopyWideMid && offered > drafts; blocks += block > 0;
        } else {
            d = split_batch_drafts(active, block ? block - 1 : drafts, topk, {fewest}, experts);
            if (d < 0) continue;  // they step alone
            if (block) d = split_dflash_batch_drafts(active, d, {fewest}, experts);
        }
        for (int l = 0; l < layers; ++l) {  // missing, or dropped for a missing one: built again between its floor and its plan
            const int low = std::min(cap[size_t(l)], std::min(least, planned[size_t(l)]));
            const int now = every ? cap[size_t(l)] : int(r.in(low, cap[size_t(l)]));
            std::vector<int> ids; for (int e = 0; e < std::min(experts, active * (d + 1) * topk); ++e) ids.push_back(e);
            check(!layer_takes_waves(ids, active * (d + 1), topk, now, true), "a step's experts do not fit a bank it finds", i);
        }
        full += every_expert && !every; missing += !every;
    }
    check(copies > 1000 && blocks > 1000 && below_floor > 1000 && full > 1000 && missing > 5000, "too few cases of one kind");

    // mixed rates: a bank of slots of their own size holds any sure() experts together, not any slots() experts
    long wide = 0;
    for (long i = 0; i < 300; ++i) {
        const int topk = 8, sequences = int(r.in(2, 4)), drafts = int(r.in(0, 3)), slots = int(r.in(70, 200));
        std::vector<SizedSlots::Size> size;
        for (int e = 0; e < experts; ++e) { const uint32_t b = uint32_t(100 * r.in(2, 5)); size.push_back({b, b, b}); }
        const SizedSlots own(size, topk, topk * (drafts + 1) * sequences);
        const int fewest = least_bank_slots(true, slots, slots, own.sure(), experts);
        const int d = solo_drafts_held(kCopyWideMid, drafts, topk, fewest, experts);
        std::vector<int> ids(size_t(experts), 0); std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return size[size_t(a)][0] > size[size_t(b)][0]; });  // the widest first
        ids.resize(size_t((d + 1) * topk));
        check(own.together(own.room(slots), ids), "the widest experts of a step do not fit a mixed-rate bank together", i);
        wide += d < kCopyWideMid;
    }
    check(wide > 50, "too few mixed-rate banks that hold less than a copy window");
}

// ---- RAM a container leaves ----

void container_memory_is_read_from_kernel_text() {
    part = "cgroup memory";
    Rng r(7);
    for (long i = 0; i < 20000; ++i) {
        const size_t limit = r.in(1, 128) << 30;
        size_t held = 0;
        std::vector<std::string> lines, old_lines;
        for (const char * k : {"anon", "shmem", "kernel", "sock"}) {  // memory reclaim cannot free
            const size_t v = r.one_in(5) ? 0 : r.in(0, limit / 3);
            held += v; lines.push_back(std::string(k) + " " + std::to_string(v));
        }
        // lines that only look like them, and memory that can be freed
        for (const char * k : {"file", "kernel_stack", "anon_thp", "shmem_thp", "inactive_anon", "active_anon", "file_mapped", "slab", "percpu", "sock_other", "vmalloc"})
            lines.push_back(std::string(k) + " " + std::to_string(r.in(1, limit)));
        std::shuffle(lines.begin(), lines.end(), r.g);
        std::string stat; for (const auto & l : lines) stat += l + "\n";
        const std::string max = std::to_string(limit) + "\n";
        check(cgroup_available(max, stat) == (held < limit ? limit - held : 0), "not the limit less what is held", i);
        check(cgroup_available("max\n", stat) == SIZE_MAX, "a group without a limit has one", i);

        const size_t rss = r.in(0, limit / 2), shmem = r.in(0, limit * 3 / 4);  // cgroup v1: the group's own lines and the totals
        old_lines = {"rss 1", "shmem 1", "cache 5", "rss_huge 7", "total_rss_huge 9", "total_cache 11", "total_inactive_file 13",
                     "total_rss " + std::to_string(rss), "total_shmem " + std::to_string(shmem)};
        std::shuffle(old_lines.begin(), old_lines.end(), r.g);
        stat.clear(); for (const auto & l : old_lines) stat += l + "\n";
        check(cgroup_v1_available(max, "0\n", stat) == (rss + shmem < limit ? limit - rss - shmem : 0), "version 1: not the limit less what is held", i);
    }
}

void eager_dpos_host_gather_survives_epoch_and_slot_switches() {
    part = "eager d_pos host gather epoch";
    Rng r(11);
    const int owner_a = 1, owner_b = 2, slot0_k = 10, slot1_k = 20;
    const int dec_rows = qsa_gather_rows(kQsaGatherDecodeQueries);
    HostGatherEpoch ep;
    uint64_t kv_epoch = 0;
    const void * cached_owner = nullptr;
    const void * cached_keys = nullptr;
    uint64_t cached_epoch = UINT64_MAX;
    ep.mark_fresh(kv_epoch, &owner_a);
    cached_owner = &owner_a;
    cached_epoch = kv_epoch;

    for (long step = 0; step < 5000; ++step) {
        if (r.one_in(5)) ++kv_epoch;  // mid-decode VMM spill or reply growth bumps kv_epoch
        const void * cur_owner = r.one_in(9) ? static_cast<const void *>(&owner_b) : static_cast<const void *>(&owner_a);
        const void * cur_keys = r.one_in(2) ? static_cast<const void *>(&slot0_k) : static_cast<const void *>(&slot1_k);
        const bool d_pos_set = r.one_in(2);      // includes eager DFlash2 tree steps where d_pos != nullptr
        const bool capturing = d_pos_set && r.one_in(4);
        if (capturing && r.one_in(2)) {          // FullStepGraph pre-capture refresh outside capture
            ep.mark_reset(kv_epoch, cur_owner, cur_keys);
            cached_owner = cur_owner; cached_keys = cur_keys; cached_epoch = kv_epoch;
        }
        bool epoch_ok = ep.ok(kv_epoch, cur_owner, cur_keys);
        const bool did_reset = qsa_gather_should_eager_reset(true, true, epoch_ok, capturing);
        check(!(capturing && did_reset), "reset issued inside CUDA graph capture", step);
        if (did_reset) {
            ep.mark_reset(kv_epoch, cur_owner, cur_keys);
            cached_owner = cur_owner; cached_keys = cur_keys; cached_epoch = kv_epoch;
            epoch_ok = true;
        }
        const bool runs_gather = d_pos_set
            ? qsa_gather_dpos_ready(4096, 2048, dec_rows, 8, 2051, epoch_ok)
            : true;
        if (!capturing) {
            check(runs_gather, "eager step (including d_pos tree verify) dropped out of QsaGather", step);
        }
        if (runs_gather) {
            ep.bind_keys(kv_epoch, cur_owner, cur_keys);
            if (!cached_keys) cached_keys = cur_keys;
            check(cached_epoch == kv_epoch && cached_owner == cur_owner && cached_keys == cur_keys,
                  "QsaGather ran against un-reset cache of another epoch, engine or slot", step);
        }
    }
}
}  // namespace

int main() {
    plan_follows_memory_and_length();
    chosen_chunk_fits();
    lent_banks_make_the_room_and_come_back();
    slots_stay_inside_the_memory();
    planned_rows_fit_as_pages();
    written_host_pages_are_counted();
    growing_chat_moves_what_was_counted();
    banks_come_back_beside_the_reserve();
    steps_fit_the_banks_they_find();
    next_chunk_gets_its_room();
    container_memory_is_read_from_kernel_text();
    eager_dpos_host_gather_survives_epoch_and_slot_switches();
    std::printf(fails ? "MEMORY_INVARIANTS FAIL (%d)\n" : "MEMORY_INVARIANTS PASS\n", fails);
    return fails ? 1 : 0;
}
