// Conversation state store / directory (src/kv/conversation_state.hpp), no GPU: the local store keeps the prompt park's
// rules (differential against PromptPark on random operations), entity tags, the byte budget, buffers handed back to the
// engine's pool, and the directory's ownership with stale owners.
#include "../src/kv/conversation_state.hpp"
#include "../src/kv/prompt_park.hpp"
#include "../tools/serve/state_peer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <random>
#include <stdexcept>
#include <sstream>
#include <string>

using namespace tqllm;
static int failures = 0;
static void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; } }

static size_t asked = 0;  // bytes requested from operator new
void * operator new(size_t n) {
    asked += n;
    if (void * p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }

static int pool_returns = 0;
static StateBlob blob(uint64_t conv, size_t bytes, const std::string & entity = "a", uint32_t positions = 10) {
    StateBlob b;
    b.meta.conv = conv; b.meta.positions = positions; b.meta.entity = entity; b.meta.layout = "test";
    b.meta.tokens.assign(positions, uint32_t(conv));
    StatePart p;
    p.kind = StatePart::Kind::KvRows; p.layer = 0; p.bytes = bytes;
    p.data = std::shared_ptr<void>(new char[bytes ? bytes : 1], [](void * q) { delete[] static_cast<char *>(q); ++pool_returns; });
    b.parts.push_back(std::move(p));
    return b;
}

int main() {
    using Put = ConversationStateStore::Put;
    using W = StateLocation::Where;
    {   // the prompt park's walk-through, through the store
        auto s = make_state_store("local", {3});
        check(s->put(blob(1, 10)) == Put::Stored && s->put(blob(2, 10)) == Put::Stored && s->put(blob(3, 10)) == Put::Stored, "free spaces first");
        check(s->put(blob(2, 12)) == Put::Replaced && s->stats().bytes == 32, "one state per conversation: the newest replaces the old");
        s->protect(1);
        check(s->put(blob(4, 10)) == Put::Stored && s->where(3).where == W::None && s->where(1).where == W::Here, "full: the oldest unprotected goes, the queued one stays");
        s->retire(2);
        check(s->put(blob(5, 10)) == Put::Stored && s->where(2).where == W::None && s->stats().dead_overwritten == 1, "a finished conversation goes first");
        auto t = s->take(1, "a");
        check(t && t->meta.conv == 1 && s->where(1).where == W::None && s->stats().taken == 1, "take moves the state out");
        check(s->take(4, "b") == nullptr && s->stats().denied == 1 && s->where(4).where == W::Here, "another entity is denied; the state stays");
        s->protect(4); s->protect(5);
        check(s->put(blob(6, 10)) == Put::Stored, "the taken space is free again");
        s->protect(6);
        check(s->put(blob(7, 10)) == Put::NoRoom && s->stats().no_room == 1, "every state protected: no room");
        s->release(5);
        check(s->put(blob(7, 10)) == Put::Stored && s->where(5).where == W::None, "released protection makes it evictable");
        std::vector<uint64_t> order;
        s->for_each([&](const StateMeta & m) { order.push_back(m.conv); });
        check(order == std::vector<uint64_t>{7, 6, 4}, "for_each: newest first");
        check(s->evict(6) && !s->evict(6) && s->where(6).where == W::None, "evict drops the state once");
    }
    {   // differential: the store and PromptPark make the same choices on random operations
        std::mt19937 rng(11);
        for (int trial = 0; trial < 40; ++trial) {
            const int spaces = 1 + int(rng() % 6);
            auto s = make_state_store("local", {spaces});
            PromptPark p(spaces);
            bool same = true;
            for (int op = 0; op < 400 && same; ++op) {
                const uint64_t c = 1 + rng() % 12;
                switch (rng() % 6) {
                    case 0: case 1: { const bool kept = s->put(blob(c, 8)) != Put::NoRoom; same = kept == (p.park(c) >= 0); break; }
                    case 2: { const bool got = s->take(c, "a") != nullptr; same = got == (p.pickup(c) >= 0); break; }
                    case 3: s->protect(c); p.protect(c); break;
                    case 4: s->release(c); p.release(c); break;
                    case 5: s->retire(c); p.retire(c); break;
                }
                for (uint64_t q = 1; q <= 12 && same; ++q) same = (s->where(q).where == W::Here) == (p.where(q) >= 0);
            }
            check(same, "local store == PromptPark, trial " + std::to_string(trial));
        }
    }
    {   // byte budget: evictions in the park's order until the new state fits; larger than the budget: refused
        auto s = make_state_store("local", {8, 100});
        check(s->put(blob(1, 40)) == Put::Stored && s->put(blob(2, 40)) == Put::Stored, "two fit");
        s->retire(2);
        check(s->put(blob(3, 40)) == Put::Stored && s->where(2).where == W::None && s->where(1).where == W::Here && s->stats().bytes == 80,
              "over budget: the dead one goes first");
        s->protect(1); s->protect(3);
        check(s->put(blob(4, 40)) == Put::NoRoom && s->stats().bytes == 80, "only protected states left: no room");
        check(s->put(blob(5, 101)) == Put::Refused, "larger than the budget: refused");
        check(s->put(blob(1, 60)) == Put::Replaced && s->stats().bytes == 100, "a replacement counts its own old bytes as free");
        StateBlob d = blob(9, 4); d.parts[0].memory = StatePart::Memory::Device;
        check(s->put(std::move(d)) == Put::Refused, "the local store keeps host parts only");
        // make_room pre-checks and evicts unprotected states before export allocation
        auto mr = make_state_store("local", {8, 100});
        check(mr->put(blob(1, 40)) == Put::Stored && mr->put(blob(2, 40)) == Put::Stored, "make_room setup");
        check(!mr->make_room(3, 101) && mr->stats().bytes == 80, "make_room refuses oversized state without evicting");
        mr->protect(1); mr->protect(2);
        check(!mr->make_room(3, 40) && mr->where(1).where == W::Here && mr->where(2).where == W::Here,
              "make_room fails without dropping protected states");
        mr->release(1);
        check(mr->make_room(3, 40) && mr->where(1).where == W::None && mr->stats().bytes == 40,
              "make_room evicts oldest unprotected state so incoming allocation fits");
    }
    {   // buffers go back to the engine's pool when a state is replaced, evicted or released by its taker
        pool_returns = 0;
        auto s = make_state_store("local", {2});
        s->put(blob(1, 8)); s->put(blob(1, 8));
        check(pool_returns == 1, "replaced: the old buffer returns");
        s->put(blob(2, 8)); s->put(blob(3, 8));
        check(pool_returns == 2, "evicted: its buffer returns");
        { auto t = s->take(2, "a"); check(pool_returns == 2, "taken: the buffer stays with the taker"); }
        check(pool_returns == 3, "the taker done: it returns");
    }
    {   // directory: one live owner per conversation; a stale owner loses it
        auto now = std::chrono::steady_clock::time_point{};
        auto d = make_state_directory("local", std::chrono::seconds(30), [&] { return now; });
        check(d->claim(7, 0) && !d->claim(7, 1) && d->owner(7) == 0, "one owner; another live box cannot claim");
        d->announce(7, 0, 512, 4096, "L");
        const auto e = d->entry(7);
        check(e.box == 0 && e.positions == 512 && e.bytes == 4096 && e.layout == "L", "announce records positions, bytes, layout");
        d->heartbeat(1);
        now += std::chrono::seconds(31); d->heartbeat(1);
        check(d->owner(7) == -1 && d->claim(7, 1) && d->owner(7) == 1, "box 0 not seen for 30 s: box 1 claims it");
        d->release(7, 0);
        check(d->owner(7) == 1, "a release by a box that no longer owns it changes nothing");
        d->release(7, 1);
        check(d->owner(7) == -1, "released");
    }
    {   // a store with a directory: puts claim and announce, takes and evictions release, another box's state is Peer
        auto d = make_state_directory("local");
        StateStoreOptions o; o.spaces = 2; o.box = 0; o.directory = d.get();
        auto s = make_state_store("local", o);
        check(s->put(blob(1, 8, "a", 64)) == Put::Stored && d->owner(1) == 0 && d->entry(1).positions == 64, "put claims and announces");
        check(d->claim(2, 1) && s->where(2).where == W::Peer && s->where(2).box == 1, "another box's conversation: Peer");
        check(s->put(blob(2, 8)) == Put::Refused, "another live box owns it: refused here");
        s->take(1, "a");
        check(d->owner(1) == -1, "take releases");
        s->put(blob(3, 8)); s->put(blob(4, 8)); s->put(blob(5, 8));
        check(d->owner(3) == -1 && d->owner(5) == 0, "an evicted state is released");
    }
    {   // one blob as a file, and the layout check names the first differing field
        StateBlob b = blob(42, 64, "ent", 9); b.meta.turn = 3;
        std::memset(b.parts[0].data.get(), 0x5a, 64);
        StatePart e; e.kind = StatePart::Kind::Engine; e.layer = -1; e.bytes = 0; e.data = std::shared_ptr<void>(new char[1], [](void * q) { delete[] static_cast<char *>(q); });
        b.parts.push_back(e);
        const std::string path = "conversation_state_test.bin";
        write_state_blob(path, b);
        const StateBlob r = read_state_blob(path);
        check(r.meta.conv == 42 && r.meta.turn == 3 && r.meta.positions == 9 && r.meta.tokens == b.meta.tokens && r.meta.layout == "test" &&
              r.meta.entity == "ent" && r.parts.size() == 2 && r.parts[0].bytes == 64 && r.parts[0].layer == 0 && r.parts[1].bytes == 0 &&
              std::memcmp(r.parts[0].data.get(), b.parts[0].data.get(), 64) == 0, "a state file reads back the same blob");
        { std::ofstream t(path, std::ios::binary | std::ios::trunc); t << "TQSTATE1"; }
        try { read_state_blob(path); check(false, "a truncated file throws"); } catch (const std::runtime_error &) {}
        {   // a part larger than the reader's first piece of memory
            StateBlob big = blob(43, (size_t(40) << 20) + 3, "", 9);
            auto * d = static_cast<unsigned char *>(big.parts[0].data.get());
            for (size_t i = 0; i < big.parts[0].bytes; ++i) d[i] = static_cast<unsigned char>(i * 7 + (i >> 16));
            write_state_blob(path, big);
            asked = 0;
            const StateBlob back = read_state_blob(path);
            check(asked < big.parts[0].bytes + (size_t(1) << 20), "the size of a file is known: one allocation, no copies");
            check(back.parts[0].bytes == big.parts[0].bytes && std::memcmp(back.parts[0].data.get(), d, back.parts[0].bytes) == 0, "a 40 MB part reads back the same");
            std::string sent;
            encode_state_blob(big, [&](const void * q, size_t n) { sent.append(static_cast<const char *>(q), n); return true; });
            size_t at = 0, ahead = 0;
            asked = 0;
            const StateBlob got = decode_state_blob([&](void * q, size_t n) { ahead = std::max(ahead, n > at ? n - at : 0); std::memcpy(q, sent.data() + at, n); at += n; return true; }, sent.size(), "wire");
            check(std::memcmp(got.parts[0].data.get(), d, big.parts[0].bytes) == 0, "a 40 MB part arrives the same");
            check(ahead <= size_t(16) << 20, "a sender's part: no more memory than 16 MB or what has arrived");
            check(asked < size_t(1) << 20, "a sender's part grows in place");
        }
        std::remove(path.c_str());
        std::string wire;  // the socket form: the same bytes, its size known up front, a ceiling on the reader
        check(encode_state_blob(b, [&](const void * q, size_t n) { wire.append(static_cast<const char *>(q), n); return true; }) && wire.size() == encoded_size(b),
              "encoded_size is the stream's length");
        size_t at = 0;
        auto src = [&](void * q, size_t n) { if (at + n > wire.size()) return false; std::memcpy(q, wire.data() + at, n); at += n; return true; };
        const StateBlob w = decode_state_blob(src, wire.size(), "wire");
        check(w.meta.conv == 42 && w.parts.size() == 2 && std::memcmp(w.parts[0].data.get(), b.parts[0].data.get(), 64) == 0, "a streamed blob decodes back");
        at = 0;
        try { decode_state_blob(src, 100, "wire"); check(false, "over the ceiling throws"); } catch (const std::runtime_error & e) { check(std::string(e.what()).find("ceiling") != std::string::npos, "the ceiling is named"); }
        at = 0; wire.resize(wire.size() - 10);
        try { decode_state_blob(src, SIZE_MAX, "wire"); check(false, "a cut stream throws"); } catch (const std::runtime_error & e) { check(std::string(e.what()).find("truncated") != std::string::npos, "truncation is named"); }
        check(layout_mismatch("v=1|model=a|rank=0", "v=1|model=a|rank=0").empty(), "equal layouts");
        check(layout_mismatch("v=1|model=a|rank=1", "v=1|model=a|rank=0") == "rank: got 1, want 0", "the differing field is named");
        check(layout_mismatch("v=1|model=a", "v=1|model=a|part0=bf16[9][256]") == "part0: got (none), want bf16[9][256]", "a missing field is named");
    }
    {   // the owner's answer: whole numbers only
        const auto refused = [](const std::string & length, const std::string & positions) {
            tqserve::StateFetch r;
            return !tqserve::read_state_head("HTTP/1.1 200 OK\r\nContent-Length: " + length + "\r\nX-Tqllm-State-Positions: " + positions + "\r\nX-Tqllm-State-Conv: 7", r).empty();
        };
        tqserve::StateFetch r;
        check(tqserve::read_state_head("HTTP/1.1 200 OK\r\nContent-Length: 4294967296\r\nX-Tqllm-State-Positions: 3\r\nX-Tqllm-State-Conv: 7", r).empty() &&
              r.bytes == size_t(4294967296) && r.positions == 3 && r.owner_conv == 7, "size, positions and conversation");
        for (const char * bad : {"0.5", "1e3", "12x", "-1", "0", "", " 5", "nan", "99999999999999999999"}) check(refused(bad, "3") && refused("100", bad), std::string("a size or position of '") + bad + "' is refused");
        check(refused("4294967297", "3") && refused("100", "4294967296"), "above the ceiling");
        tqserve::Peer p; double held = 0;
        check(tqserve::parse_state_owner("127.0.0.1:80;positions=12", p, held) && held == 12, "an owner with its positions");
        for (const char * bad : {"0.5", "12x", "-1", ""}) check(!tqserve::parse_state_owner(std::string("127.0.0.1:80;positions=") + bad, p, held), std::string("positions=") + bad + " is refused");
    }
    {   // a kept state is the chat's text: no lending or fetching without the shared key
        const tqserve::Peer owner{"127.0.0.1", 9000};
        const auto received = [](const std::string & text) { return tqserve::split_request(std::vector<uint8_t>(text.begin(), text.end()), 1 << 20); };
        for (const char * path : {"/v1/state/fetch", "/v1/state/ack"}) {
            const auto r = received(tqserve::state_request(owner, path, "{\"conv\":7}", "secret"));
            check(r.ok() && r.method == "POST" && r.path == path && std::string(r.body.begin(), r.body.end()) == "{\"conv\":7}", std::string(path) + " arrives whole");
            check(tqserve::state_request_allowed(r, "secret"), std::string(path) + " with the shared key is answered");
            check(!tqserve::state_request_allowed(r, "secret2") && !tqserve::state_request_allowed(r, "secre"), std::string(path) + " with another key is refused");
        }
        const auto bare = received("POST /v1/state/fetch HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}");
        check(bare.ok() && !tqserve::state_request_allowed(bare, "secret"), "a request without a key is refused");
        check(!tqserve::state_request_allowed(bare, "") && !tqserve::state_request_allowed(received(tqserve::state_request(owner, "/v1/state/fetch", "{}", "")), ""),
              "a box without a key answers nobody");
        for (const char * text : {"secret", "secret\n", "secret\r\n", "secret\r\nnotes\r\n"}) {  // a key file of any system, both ways
            std::istringstream file(text);
            const std::string key = tqserve::read_api_key(file);
            check(key == "secret" && tqserve::state_request_allowed(received(tqserve::state_request(owner, "/v1/state/fetch", "{}", key)), key), "the key of a file with any line end");
        }
        { std::istringstream file("\r\n"); check(tqserve::read_api_key(file).empty(), "a key file with an empty line has no key"); }
        check(!tqserve::state_key_problem("").empty() && tqserve::state_key_problem("secret").empty(), "the server does not start without a key");
    }
    try { make_state_store("nope", {1}); check(false, "unknown backend throws"); } catch (const std::invalid_argument &) {}
    try { make_state_store("local", {0}); check(false, "no spaces throws"); } catch (const std::invalid_argument &) {}
    {   // consume_slot export failure after layer N must sync, discard partial buffers, drop the entire slot, log, and return false
        struct FakeSlot {
            bool has_model = true;
            std::vector<uint8_t> layer_kv = {1, 1, 1, 1, 1};
            int snap = 512, live = 10;
            uint64_t conv = 7;
            std::vector<int> seq = {1, 2, 3};
        };
        auto run_case = [](bool consume, int fail_layer) {
            FakeSlot slot;
            std::vector<size_t> partial;
            bool synced = false, finalized = false, logged = false, threw = false;
            auto export_layer = [&](int l) {
                if (l == fail_layer) throw std::bad_alloc();
                partial.push_back(64);
                if (consume && l < 4) slot.layer_kv[size_t(l)] = 0;
            };
            auto finalize = [&] { finalized = true; };
            auto sync_cleanup = [&] { synced = true; partial.clear(); };
            auto drop_slot = [&] {
                slot.has_model = false; slot.layer_kv.assign(5, 0);
                slot.snap = slot.live = 0; slot.conv = 0; slot.seq.clear();
            };
            auto log_error = [&](const char * what) { logged = what && *what; };
            bool ok = false;
            try {
                ok = run_state_export_layers(
                    4, consume, export_layer, finalize, sync_cleanup, drop_slot, log_error);
            } catch (const std::bad_alloc &) { threw = true; }
            return std::tuple{ok, threw, synced, finalized, logged, partial.size(),
                              slot.has_model, slot.snap, slot.conv, slot.seq.size(), slot.layer_kv[0]};
        };
        const auto [ok1, threw1, synced1, fin1, log1, part1, hm1, snap1, conv1, seq1, l0_1] = run_case(true, 2);
        check(!ok1 && !threw1 && synced1 && !fin1 && log1 && part1 == 0 &&
              !hm1 && snap1 == 0 && conv1 == 0 && seq1 == 0 && !l0_1,
              "consume_slot alloc fail after layer 2: syncs, cleans partial buffers, drops whole slot, logs, returns false");
        const auto [ok2, threw2, synced2, fin2, log2, part2, hm2, snap2, conv2, seq2, l0_2] = run_case(false, 2);
        check(!ok2 && threw2 && synced2 && !fin2 && !log2 && part2 == 0 &&
              hm2 && snap2 == 512 && conv2 == 7 && seq2 == 3 && l0_2,
              "non-consume alloc fail after layer 2: syncs, cleans partial buffers, preserves slot, rethrows");
        const auto [ok3, threw3, synced3, fin3, log3, part3, hm3, snap3, conv3, seq3, l0_3] = run_case(true, -1);
        check(ok3 && !threw3 && !synced3 && fin3 && !log3 && part3 == 5 &&
              !hm3 && snap3 == 0 && conv3 == 0 && seq3 == 0,
              "consume_slot normal export: finalizes and drops slot cleanly");
    }
    if (failures) return 1;
    std::puts("conversation_state: ok");
    return 0;
}
