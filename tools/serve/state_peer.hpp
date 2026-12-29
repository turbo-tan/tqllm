#pragma once
// Conversation states between boxes (task 30): a box that serves a follow-up turn whose kept state another box holds
// fetches it over the link instead of prefilling the shared prefix again. The owner answers on its internal listener
// (tqserve --state-listen LINK_IP:PORT, never the API port): POST /v1/state/fetch {"tokens": [...], "entity": "...",
// "max_bytes": N} -> 200 + the blob (src/kv/conversation_state.hpp encoding) with X-Tqllm-State-Positions / -Conv, or
// 404; POST /v1/state/ack {"conv": C} after the fetcher stored it (the owner then drops its parked copy: two-phase, a
// failed fetch leaves the owner's state alone). A kept state is the text of somebody's chat: both sides need the boxes'
// shared API key, and the owner answers nothing without it. A fetch that prices above the prefill it saves, times out, exceeds the
// ceiling or loses the owner falls back to prefilling here; every decision is logged with its numbers.
#include "peer.hpp"
#include "kv/conversation_state.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <istream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace tqserve {

constexpr size_t kStateFetchMax = size_t(4) << 30;  // a fetch above this is refused (the park's own budget)

// measured link rate (bytes / s of the last fetches; 0 until one ran: a fetch is then priced at 1 GB/s)
struct LinkRate {
    std::mutex m; double bps = 0;
    void note(size_t bytes, double s) { if (s <= 0) return; std::lock_guard<std::mutex> g(m); const double r = double(bytes) / s; bps = bps > 0 ? 0.7 * bps + 0.3 * r : r; }
    double measured() { std::lock_guard<std::mutex> g(m); return bps; }
    double get() { const double rate = measured(); return rate > 0 ? rate : 1e9; }
};

// a whole number and nothing else ("0.5", "12x", "-1" and "" are refused)
inline bool whole_number(std::string_view s, uint64_t & v) {
    const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), v);
    return error == std::errc() && end == s.data() + s.size();
}

// "host:port;positions=N" -> peer + N
inline bool parse_state_owner(const std::string & v, Peer & p, double & positions) {
    const size_t semi = v.find(';');
    if (!parse_peer(v.substr(0, semi), p)) return false;
    positions = 0;
    if (semi != std::string::npos && v.compare(semi + 1, 10, "positions=") == 0) {
        uint64_t n = 0;
        if (!whole_number(std::string_view(v).substr(semi + 11), n)) return false;
        positions = double(n);
    }
    return true;
}

inline std::string tokens_json(const std::vector<uint32_t> & t, const std::string & entity, size_t max_bytes) {
    std::string s = "{\"entity\":\"";
    for (char c : entity) if (c != '"' && c != '\\' && c >= 0x20) s += c;
    s += "\",\"max_bytes\":" + std::to_string(max_bytes) + ",\"tokens\":[";
    for (size_t i = 0; i < t.size(); ++i) { if (i) s += ','; s += std::to_string(t[i]); }
    return s + "]}";
}

// Why this box may not lend or fetch states ("" = fine). Without a key any program that reaches the port could read chats.
inline std::string state_key_problem(const std::string & api_key) {
    return api_key.empty() ? "--state-listen and --state-peer need --api-key or --api-key-file, the same key on every box: a kept state holds the chat's text" : "";
}

// The key in a --api-key-file: its first line, without the \r of a file written on Windows (a header value loses it too).
inline std::string read_api_key(std::istream & file) {
    std::string key;
    std::getline(file, key);
    if (!key.empty() && key.back() == '\r') key.pop_back();
    return key;
}

// Whether this box may fetch from `owner`: only from a listener named with --state-peer, for the request carries the key.
inline bool is_state_peer(const std::vector<Peer> & state_peers, const Peer & owner) {
    return std::any_of(state_peers.begin(), state_peers.end(), [&](const Peer & p) { return p.host == owner.host && p.port == owner.port; });
}

inline bool state_request_allowed(const Request & r, const std::string & api_key) {
    return !api_key.empty() && r.authorization == "Bearer " + api_key;
}

inline std::string state_request(const Peer & owner, const std::string & path, const std::string & body, const std::string & api_key) {
    return "POST " + path + " HTTP/1.1\r\nHost: " + owner.host + "\r\nConnection: close\r\nAuthorization: Bearer " + api_key +
           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

struct StateFetch {
    bool ok = false;
    std::string why;            // why not (logged by the caller)
    size_t bytes = 0; uint32_t positions = 0; uint64_t owner_conv = 0;
    double seconds = 0;
};

// The owner's answer up to the blob: its size, positions and conversation go to `r`. Returns why it cannot be used ("" = fine).
inline std::string read_state_head(const std::string & head, StateFetch & r) {
    if (head.rfind("HTTP/1.1 200", 0) != 0) return "owner answered " + head.substr(0, head.find("\r\n"));
    auto field = [&](const std::string & name, uint64_t & v) {
        const size_t p = head.find("\r\n" + name + ": ");
        if (p == std::string::npos) return false;
        const size_t at = p + name.size() + 4;
        return whole_number(std::string_view(head).substr(at, std::min(head.find("\r\n", at), head.size()) - at), v);
    };
    uint64_t length = 0, positions = 0, conv = 0;
    if (!field("Content-Length", length) || !field("X-Tqllm-State-Positions", positions) || !length || !positions) return "owner's answer names no size / positions";
    if (length > kStateFetchMax || positions > UINT32_MAX) return "owner names a state above the fetch ceiling";
    r.bytes = size_t(length); r.positions = uint32_t(positions); r.owner_conv = field("X-Tqllm-State-Conv", conv) ? conv : 0;
    return {};
}

// Fetches the owner's best kept state for `tokens`. decide(positions, bytes) runs once the owner has named both and may
// refuse the transfer (prefill is cheaper); adopt(blob) stores it here ("" = stored). Acks the owner after a stored one.
inline StateFetch fetch_state(const Peer & owner, const std::vector<uint32_t> & tokens, const std::string & entity, const std::string & api_key, LinkRate & rate,
                              const std::function<bool(uint32_t, size_t)> & decide, const std::function<std::string(tqllm::StateBlob)> & adopt) {
    StateFetch r;
    const auto t0 = std::chrono::steady_clock::now();
    const int fd = peer_connect(owner, 1000);
    if (fd < 0) { r.why = "owner unreachable"; return r; }
    struct Close { int fd; ~Close() { tqnet::close(fd); } } close_fd{fd};
    if (!peer_send(fd, state_request(owner, "/v1/state/fetch", tokens_json(tokens, entity, kStateFetchMax), api_key))) { r.why = "owner closed the request"; return r; }
    // headers, then the body through a bounded reader: every recv waits at most 2 s, the whole body at most 5 s + 1 s per 200 MB
    std::string buf; size_t at = 0;
    auto fill = [&](int wait_ms) {
        char tmp[65536];
        auto pf = tqnet::poll_entry(fd, POLLIN);
        if (tqnet::poll(&pf, 1, wait_ms) != 1) return false;
        const ssize_t n = tqnet::recv(fd, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        buf.append(tmp, size_t(n));
        return true;
    };
    size_t head_end = std::string::npos;
    while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > 65536 || !fill(5000)) { r.why = "owner sent no answer"; return r; }
    }
    const std::string head = buf.substr(0, head_end);
    at = head_end + 4;
    if (const std::string why = read_state_head(head, r); !why.empty()) { r.why = why; return r; }
    if (!decide(r.positions, r.bytes)) { r.why = "prefill is cheaper"; return r; }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000 + int64_t(r.bytes / (200u << 20)) * 1000);
    size_t taken = 0;
    auto source = [&](void * p, size_t n) {
        auto * out = static_cast<char *>(p);
        while (n) {
            if (at < buf.size()) {
                const size_t k = std::min(n, buf.size() - at);
                std::memcpy(out, buf.data() + at, k); out += k; n -= k; at += k; taken += k;
                if (at == buf.size()) { buf.clear(); at = 0; }
                continue;
            }
            if (std::chrono::steady_clock::now() > deadline || !fill(2000)) return false;
        }
        return true;
    };
    tqllm::StateBlob blob;
    try { blob = tqllm::decode_state_blob(source, r.bytes, "state from " + owner.host); }
    catch (const std::exception & e) { r.why = e.what(); return r; }
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    rate.note(r.bytes, r.seconds);
    if (const std::string why = adopt(std::move(blob)); !why.empty()) { r.why = why; return r; }
    r.ok = true;
    if (r.owner_conv) {  // the owner drops its parked copy now; a lost ack only leaves it parked (an eviction takes it later)
        const int afd = peer_connect(owner, 500);
        if (afd >= 0) {
            peer_send(afd, state_request(owner, "/v1/state/ack", "{\"conv\":" + std::to_string(r.owner_conv) + "}", api_key));
            char tmp[256]; auto pf = tqnet::poll_entry(afd, POLLIN); if (tqnet::poll(&pf, 1, 500) == 1) (void) tqnet::recv(afd, tmp, sizeof tmp, 0);
            tqnet::close(afd);
        }
    }
    return r;
}

// The owner's answer to a fetch: headers, then the blob straight onto the socket. stall_ms (TQLLM_DEBUG=state_fetch_stall,
// the kill test) waits after the first part so the owner can be stopped mid-transfer.
inline bool send_state(int client, const tqllm::StateBlob & b, int stall_ms) {
    const size_t n = tqllm::encoded_size(b);
    const std::string head = "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: " + std::to_string(n) +
                             "\r\nX-Tqllm-State-Positions: " + std::to_string(b.meta.positions) + "\r\nX-Tqllm-State-Conv: " + std::to_string(b.meta.conv) +
                             "\r\nConnection: close\r\n\r\n";
    if (!peer_send(client, head)) return false;
    size_t sent = 0; bool stalled = false;
    return tqllm::encode_state_blob(b, [&](const void * p, size_t k) {
        const auto * c = static_cast<const char *>(p);
        for (size_t off = 0; off < k;) {
            const ssize_t w = tqnet::send(client, c + off, k - off, MSG_NOSIGNAL);
            if (w <= 0) return false;
            off += size_t(w); sent += size_t(w);
        }
        if (stall_ms > 0 && !stalled && sent > (n >> 4)) { stalled = true; std::this_thread::sleep_for(std::chrono::milliseconds(stall_ms)); }
        return true;
    });
}

}  // namespace tqserve
