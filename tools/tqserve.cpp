#include "engine/registry.hpp"
#include "tokenizer_path.hpp"
#include "auto_drafter.hpp"
#include "serve/http.hpp"
#include "serve/monitor_server.hpp"
#include "serve/scheduler.hpp"
#include "serve/peer.hpp"
#include "serve/state_peer.hpp"
#include "serve/net.hpp"
#include "serve/session.hpp"
#include "serve/api_adapters.hpp"
#include "serve/stream_heartbeat.hpp"
#include "serve/chat_renderer.hpp"
#include "serve/embeddings.hpp"
#include "serve/cuda_health.hpp"
#include "serve/server_lease.hpp"
#include "serve/ahead_worker.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "tqsense.hpp"
#include "flags_gen.hpp"
#if TQLLM_WITH_CUDA
#include "device_code.hpp"
#include "kv_format.hpp"
#include "models/qwen/qwen35/pplx_embed.hpp"
#include "plugin_format.hpp"
#endif
#if TQLLM_WITH_CUDA || TQLLM_WITH_DEVICE_TELEMETRY
#include "device_free_cuda.hpp"
#endif
#include "kv_store.hpp"
#include "load_guard.hpp"
#include "device_free.hpp"
#include "vision_plan.hpp"
#include "mmproj_compat.hpp"

#if TQLLM_WITH_CUDA || TQLLM_WITH_VISION || TQLLM_WITH_CUDA_HEALTH || TQLLM_WITH_DEVICE_TELEMETRY
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <cerrno>
#include <cstdio>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iostream>
#include <atomic>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <chrono>
#include <memory>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include <stdexcept>
#include <string>
#include <vector>

#include <cstdlib>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {
constexpr uint64_t MAX_HEADER = 64 * 1024;
constexpr uint64_t MAX_BODY = 64 * 1024 * 1024;  // base64 images
std::atomic<int> running{1};
static_assert(std::atomic<int>::is_always_lock_free, "running flag must be lock-free for signal handler safety");

void write_signal_msg(const char * msg, size_t len) noexcept {
#if !defined(_WIN32)
    const ssize_t ignored = ::write(STDERR_FILENO, msg, len);
    (void) ignored;
#else
    std::fwrite(msg, 1, len, stderr);
#endif
}

struct ListenerGuard {
    int fd = -1;
    ~ListenerGuard() noexcept { close(); }
    void close() noexcept {
        if (fd >= 0) {
            tqnet::close(fd);
            fd = -1;
        }
    }
};

// first INT / TERM: cancel active prefill/decode and drain cleanly while keeping the listen socket bound until
// all GPU/host memory is released (so a restart cannot bind the port with half VRAM); a second signal exits at once.
void stop_server(int) {
    tqserve::ServerLease::unlink_active_async_safe();
    if (running.exchange(0, std::memory_order_relaxed) == 0) {
        static const char msg[] = "tqserve: second stop signal, exiting now\n";
        write_signal_msg(msg, sizeof msg - 1);
        std::_Exit(130);
    }
    static const char msg[] = "tqserve: stopping cleanly (cancelling in-flight work); press Ctrl+C again to exit now\n";
    write_signal_msg(msg, sizeof msg - 1);
}

bool receive_request(int fd, tqserve::Request & request, std::string & error, int & status) {
    tqserve::RequestReader reader(MAX_BODY, MAX_HEADER);
    uint8_t chunk[8192];
    while (!reader.complete() && !reader.failed()) {
        const ssize_t n = tqnet::recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0) {
            error = n == 0 ? "incomplete request" : "receive failed (error " + std::to_string(tqnet::last_error()) + ")";
            status = 400;
            return false;
        }
        reader.append(chunk, static_cast<size_t>(n));
    }
    request = reader.request();
    if (!request.ok()) {
        error = request.error;
        status = request.error == "header block too large" ? 431 :
                 request.error == "content-length above body limit" || request.error == "request too large" ? 413 : 400;
        return false;
    }
    return true;
}

bool send_all(int fd, const std::string & data) {
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = tqnet::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string response(int status, const std::string & body, const std::string & request_id = {}) {
    const char * reason = status == 200 ? "OK" : status == 400 ? "Bad Request" : status == 401 ? "Unauthorized" :
        status == 404 ? "Not Found" : status == 405 ? "Method Not Allowed" : status == 409 ? "Conflict" :
        status == 413 ? "Payload Too Large" :
        status == 431 ? "Request Header Fields Too Large" : "Internal Server Error";
    return "HTTP/1.1 " + std::to_string(status) + " " + reason +
           "\r\nContent-Type: application/json; charset=utf-8" +
           (request_id.empty() ? std::string() : "\r\nX-Request-Id: " + request_id) +
           "\r\nContent-Length: " + std::to_string(body.size()) +
           "\r\nConnection: close\r\n\r\n" + body;
}

int bind_socket(const std::string & host, uint16_t port) {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo * result = nullptr;
    tqnet::startup();
    const int gai = ::getaddrinfo(host.c_str(), nullptr, &hints, &result);
    if (gai != 0) throw std::runtime_error(std::string("invalid bind host: ") + gai_strerror(gai));
    int fd = -1;
    for (auto * it = result; it; it = it->ai_next) {
        fd = tqnet::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (fd < 0) continue;
        tqnet::set_reuse_address(fd);
        auto address = *reinterpret_cast<sockaddr_in *>(it->ai_addr);
        address.sin_port = htons(port);
        if (::bind(tqnet::raw(fd), reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0 && ::listen(tqnet::raw(fd), SOMAXCONN) == 0) break;
        tqnet::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(result);
    return fd;
}

// Tracks time since startup or last completed request for --idle-exit-seconds N (0 = disabled).
struct IdleWatch {
    uint64_t limit_s = 0;
    std::atomic<int64_t> last_ns{now_ns()};
    explicit IdleWatch(uint64_t seconds = 0) : limit_s(seconds) {}
    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void touch() { last_ns.store(now_ns(), std::memory_order_relaxed); }
    bool enabled() const { return limit_s > 0; }
    bool expired(int inflight) const {
        if (!limit_s || inflight > 0) return false;
        const int64_t elapsed_ns = now_ns() - last_ns.load(std::memory_order_relaxed);
        return elapsed_ns >= int64_t(limit_s) * 1000000000LL;
    }
    int poll_ms(int inflight, int max_ms = 500) const {
        if (!limit_s || inflight > 0) return max_ms;
        const int64_t rem_ns = int64_t(limit_s) * 1000000000LL - (now_ns() - last_ns.load(std::memory_order_relaxed));
        if (rem_ns <= 0) return 0;
        const int64_t rem_ms = (rem_ns + 999999LL) / 1000000LL;
        return int(std::min<int64_t>(rem_ms, max_ms));
    }
};

void usage() {
    std::cerr << "usage: tqserve (--model-dir DIR | --model FILE [--tokenizer FILE]) [--host IPv4] [--port N] [--context N] [--max-tokens N] [--temperature|--temp T --top-p P --top-k K --presence-penalty X --repeat-penalty R --frequency-penalty F (defaults for requests that set none; default greedy, no penalty)] [--reasoning on|off] [--reasoning-effort low|medium|xhigh] [--reasoning-budget N (-1 unlimited, 0 end now; alias --thinking-budget)] [--reasoning-budget-message TEXT] [--reasoning-answer-reserve N (default 8192; 0 = llama.cpp: budget counts inside max_tokens)] [--jinja (default) | --no-jinja] [--chat-template-file FILE] [--chat-template-kwargs JSON] [--mmproj FILE [--image-min-tokens N] [--image-max-tokens N] [--vision-cache-mb N|auto]] "
                 "[--system TEXT] [--name NAME] [--api-key KEY | --api-key-file FILE] [--np N] [--draft-max N (default: DFlash2 7, DSpark 3)] "
                 "[--monitor-port N (optional separate dashboard port; default: API port)] [--repeat-limit N (default 256, 0 off)] [--idle-exit-seconds N (default 0, off)] [--peer http://HOST:PORT ...] [--state-listen HOST:PORT] [--state-peer HOST:PORT ...] [--list-kv] [--list-flags]\n"
              << tqllm::engine_options_usage()
              << "  GET /admin/slots: allocated / active limit / busy / queued; POST /admin/slots {\"slots\": k}: live parallelism (np > 1)\n"
                 "  --drafter auto|dflash2|mtp: Qwen4-35B-A3B, one user (default auto): auto loads DFlash2 (next to the model or\n"
                 "    downloaded once) and chooses the sampled policy after GPU sizing (full-resident Ampere+ single-slot text\n"
                 "    servers drop MTP and use coupled DFlash2 for greedy and sampled requests; partial-resident, Volta,\n"
                 "    --mmproj, --self-spec, or TQFN_KEEP_MTP_WITH_DFLASH=1 servers keep MTP for sampled requests); dflash2 =\n"
                 "    DFlash2 only; mtp = MTP head only (same as --no-auto-draft)\n"
                 "  --no-auto-draft: do not attach the default drafter (= --drafter mtp)\n"
                 "  --np N: serve N requests concurrently (batched verify; drafts with -md, else one token per step); --context is split evenly across them\n"
                 "  --idle-exit-seconds N: exit cleanly after N seconds with no request in flight (0 = disabled; frees VRAM in on-demand setups)\n"
                 "  --peer URL (repeatable): other tqserve boxes with the same model; each chat request goes to the box expected to\n"
                 "    answer first (free slots, decoding load, the K/V a slot already holds for the prompt); POST /admin/route reports a box's status\n"
                 "  --mongrel-kv-immutable-path-cache: opt-in bounded path-keyed cache for immutable pages under --enable-mongrel-kv-dir (verifies file identity on hit; requires -DTQLLM_MONGRELKV=ON)\n";
}
// A generation that throws (e.g. a kernel launch that fails on a nearly full device) fails its own request only: `on_fail`
// drops what the request half-wrote (the engine's prompt cache for its slot) and a pending CUDA error is cleared, so the
// next request starts clean. A lost CUDA context (a kernel fault) fails the request and tqserve exits (cuda_health.hpp).
const char * const kFailed = "generation failed: ";
// engine_thread: the engine runs here (no scheduler); with --np the scheduler's thread checks the context itself (a device
// sync from every HTTP thread would stall the batch)
template <class F, class G> tqserve::DecodeResult guarded(F && f, G && on_fail, bool engine_thread) {
    tqserve::DecodeResult r;
    if (const std::string lost = engine_thread ? tqserve::check_cuda_context() : tqserve::context_lost() ? std::string("lost earlier") : std::string();
        !lost.empty()) {
        r.error = std::string(kFailed) + "the CUDA context was lost by an earlier request (" + lost + "); tqserve is restarting";
        return r;
    }
    try {
        static const int fault_at = tqllm::debug_int("cuda_fault");
        static std::atomic<int> requests{0};
#if TQLLM_WITH_CUDA
        if (engine_thread && fault_at > 0 && ++requests == fault_at) tqllm_cuda::debug_device_fault();
#endif
        return f();
    } catch (const std::exception & e) {
        std::cerr << "tqserve: " << kFailed << e.what() << "\n";
        try { on_fail(); } catch (...) {}
        r.error = std::string(kFailed) + e.what();
        if (engine_thread && !tqserve::check_cuda_context().empty()) r.error += " (the CUDA context is lost: tqserve is restarting)";
        return r;
    }
}

#if TQLLM_WITH_CUDA
// POST /v1/embeddings on a contextual embedding model: (status, body). Tokenizing runs on worker threads here; `on_gpu` runs
// the forward passes however the caller holds the GPU (the embedding server's lock, or the chat engine's thread).
std::pair<int, std::string> embed_request(tqllm::PplxEmbedder & m, const tqllm::Tokenizer & tokenizer, const std::string & text,
                                          const std::string & name, const std::function<void(const std::function<void()> &)> & on_gpu) {
    constexpr size_t kEmbedBatchTokens = 65536;
    tqllm::PplxEmbedder * model = &m;
    int status = 400;
    std::string body;
    const auto t_start = std::chrono::steady_clock::now();
    auto ms_since = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); };
    const auto r = tqserve::parse_embed_request(text);
    const std::string dim_error = r.error.empty() ? tqserve::check_dimensions(r, model->dim()) : std::string();
    if (!r.error.empty() || !dim_error.empty()) {
        status = 400; body = tqserve::json_error(r.error.empty() ? dim_error : r.error);
    } else {
        try {
            std::vector<std::vector<float>> vectors;
            // tokenize the entries on worker threads (the tokenizer is read-only and its piece cache is shared)
            std::vector<tqllm::EmbedInput> ins(r.docs.size());
            std::vector<std::exception_ptr> errs(r.docs.size());
            {
                const size_t nt = std::min<size_t>(r.docs.size(), std::max(1u, std::thread::hardware_concurrency()));
                std::vector<std::thread> pool;
                for (size_t t = 0; t < nt; ++t)
                    pool.emplace_back([&, t] {
                        for (size_t i = t; i < r.docs.size(); i += nt) {
                            try {
                                ins[i] = r.query ? tqllm::embed_query_input(tokenizer, model->prompt(), r.docs[i][0])
                                                 : tqllm::embed_document_input(tokenizer, model->prompt(), r.docs[i]);
                            } catch (...) { errs[i] = std::current_exception(); }
                        }
                    });
                for (auto & th : pool) th.join();
                for (auto & e : errs) if (e) std::rethrow_exception(e);
            }
            size_t request_tokens = 0;
            for (const auto & in : ins) request_tokens += in.ids.size();
            if (request_tokens > tqserve::kEmbedMaxTokens)
                throw std::invalid_argument("the request has " + std::to_string(request_tokens) + " tokens; the limit per request is " +
                                            std::to_string(tqserve::kEmbedMaxTokens));
            const double t_tok = ms_since(t_start);
            const auto t_gpu = std::chrono::steady_clock::now();
            std::vector<tqllm::EmbedInput> batch;
            size_t tokens = 0, batch_tokens = 0;
            on_gpu([&] {  // one forward at a time on the one GPU; tokenizing runs outside it
                auto flush = [&] {
                    for (auto & v : model->embed_many(batch)) vectors.push_back(std::move(v));
                    batch.clear(); batch_tokens = 0;
                };
                for (auto & in : ins) {  // entries run as segments of one pass, up to kEmbedBatchTokens (64K; the engine splits passes)
                    if (in.ids.size() > model->max_tokens())
                        throw std::invalid_argument("input of " + std::to_string(in.ids.size()) + " tokens; the model takes " +
                                                    std::to_string(model->max_tokens()));
                    if (!batch.empty() && batch_tokens + in.ids.size() > kEmbedBatchTokens) flush();
                    tokens += in.ids.size();
                    batch_tokens += in.ids.size();
                    batch.push_back(std::move(in));
                }
                if (!batch.empty()) flush();
            });
            const double t_fwd = ms_since(t_gpu);
            const auto t_out = std::chrono::steady_clock::now();
            status = 200; body = tqserve::embed_response(r, vectors, model->dim(), name, tokens);
            std::fprintf(stderr, "tqserve: embeddings %zu inputs, %zu tokens: parse + tokenize %.1f ms, forward %.1f ms, response %.1f ms\n",
                         r.docs.size(), tokens, t_tok, t_fwd, ms_since(t_out));
        } catch (const std::invalid_argument & e) {
            status = 400; body = tqserve::json_error(e.what());
        } catch (const std::exception & e) {
            std::cerr << "tqserve: embeddings failed: " << e.what() << "\n";
            status = 500; body = tqserve::json_error(std::string("embeddings failed: ") + e.what());
        }
    }
    return {status, body};
}
#endif

#if TQLLM_WITH_CUDA
// A contextual embedding GGUF (pplx-embed-v2-context): POST /v1/embeddings only. Connections run on their own threads;
// tokenizing runs in parallel, the forward passes one request at a time on the one GPU.
int serve_embeddings(const std::string & model_path, const tqllm::Tokenizer & tokenizer, const std::string & host, int port,
                     const std::string & name, const std::string & api_key, const tqllm::EngineOptions & engine,
                     uint64_t idle_exit_seconds) {
    if (engine.exact_strict && engine.prefill_fp8 == 1)
        throw std::invalid_argument("--exact strict refused --prefill-fp8 on (remove --prefill-fp8 on or use --exact off)");
    if (engine.exact && engine.prefill_fp8 == 1)
        std::cerr << "tqserve: WARN --exact on with --prefill-fp8 on: keeping BF16 prefill (pass --exact off --prefill-fp8 on for FP8)\n";
    ListenerGuard listener;  // declared before model so the port stays bound until GPU memory is released
    const tqllm::PplxEmbedOptions eopt{engine.exact, engine.prefill_fp8};
    auto model = tqllm::PplxEmbedder::load(model_path, 0, tqllm::PplxEmbedder::Mode::fast, nullptr, &eopt);
    {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t n = tokenizer.warm_cache();
        std::cerr << "tqserve: tokenizer piece cache warmed (" << n << " pieces, "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s)\n";
    }
    {  // one short document and one query at load: lazy CUDA module loading, cuBLAS setup and the activation buffers
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<tqllm::EmbedInput> warm;
        warm.push_back(tqllm::embed_document_input(tokenizer, model->prompt(), {"Warm-up document.", "Second chunk."}));
        model->embed_many(warm);
        warm.clear();
        warm.push_back(tqllm::embed_query_input(tokenizer, model->prompt(), "warm-up query"));
        model->embed_many(warm);
        std::cerr << "tqserve: embedder warmed (" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s)\n";
    }
    listener.fd = bind_socket(host, static_cast<uint16_t>(port));
    if (listener.fd < 0) throw std::runtime_error("socket bind/listen failed (error " + std::to_string(tqnet::last_error()) + ")");
    std::signal(SIGINT, stop_server);
    std::signal(SIGTERM, stop_server);
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::cerr << "tqserve: engine turbo-tan/tqllm " TQLLM_COMMIT "\n";
    std::cerr << "tqserve: embeddings on " << host << ':' << port << " (model=" << name << ", dim " << model->dim()
              << (idle_exit_seconds ? ", idle-exit=" + std::to_string(idle_exit_seconds) + "s" : std::string())
              << ", POST /v1/embeddings)\n";
    std::string models = "{\"object\":\"list\",\"data\":[{\"id\":";
    tqserve::jstr(models, name);
    models += ",\"object\":\"model\",\"owned_by\":\"tqllm\"}]}";
    std::mutex gpu;
    std::atomic<int> inflight{0};
    std::atomic<uint64_t> next_req_id{0};
    // one thread per connection (at most 64): a slow client, or a long request, never holds up /health or another accept
    auto handle = [&](int client) {
            tqnet::set_recv_timeout(client, 30);
            tqserve::Request request;
            std::string error;
            int status = 400;
            std::string body;
            const bool received = receive_request(client, request, error, status);
            const std::string req_id = tqserve::resolve_request_id(
                received ? request.request_id : std::string(),
                next_req_id.fetch_add(1, std::memory_order_relaxed) + 1);
            if (!received) {
                body = tqserve::json_error(error);
            } else if (!tqserve::request_authorized(request, api_key)) {
                status = 401; body = tqserve::json_error("invalid or missing API key");
            } else if (request.method == "GET" && request.path == "/health") {  // never waits for the GPU
                status = 200; body = "{\"status\":\"ok\"}";
            } else if (request.method == "GET" && request.path == "/v1/models") {
                status = 200; body = models;
            } else if (request.path != "/v1/embeddings") {
                status = 404; body = tqserve::json_error("not found: this server serves an embedding model (POST /v1/embeddings)");
            } else if (request.method != "POST") {
                status = 405; body = tqserve::json_error("POST /v1/embeddings");
            } else {
                std::tie(status, body) = embed_request(*model, tokenizer, std::string(request.body.begin(), request.body.end()), name,
                                                       [&](const std::function<void()> & fwd) { std::lock_guard<std::mutex> lock(gpu); fwd(); });
            }
        tqnet::set_send_timeout(client, 30);  // a client that stops reading cannot hold its thread forever
        send_all(client, response(status, body, req_id));
        tqnet::close(client);
    };
    IdleWatch idle{idle_exit_seconds};
    while (running.load(std::memory_order_relaxed)) {
        if (idle.expired(inflight.load())) {
            std::cerr << "tqserve: idle for " << idle.limit_s << " s with no request in flight; exiting cleanly\n";
            running.store(0, std::memory_order_relaxed);
            break;
        }
        {  // always poll with a short timeout so SIGINT/SIGTERM wakes the loop cleanly without closing `listener` early
            auto pf = tqnet::poll_entry(listener.fd, POLLIN);
            const int pr = tqnet::poll(&pf, 1, idle.poll_ms(inflight.load(), 200));
            if (pr == 0) continue;
            if (pr < 0) {
                const int e = tqnet::last_error();
                if (!running.load(std::memory_order_relaxed) || tqnet::interrupted(e)) break;
                continue;
            }
            if (!running.load(std::memory_order_relaxed)) break;
        }
        const int client = tqnet::accept(listener.fd);
        if (client < 0) {
            const int e = tqnet::last_error();
            if (!running.load(std::memory_order_relaxed) || tqnet::interrupted(e)) break;
            continue;
        }
        idle.touch();
        if (inflight >= 64) {
            tqnet::set_send_timeout(client, 5);
            send_all(client, response(503, tqserve::json_error("too many connections")));
            tqnet::close(client);
            continue;
        }
        ++inflight;
        try {
            std::thread([&, client] {
                try { handle(client); }
                catch (const std::exception & e) {
                    std::fprintf(stderr, "tqserve: embeddings request failed: %s\n", e.what());
                    send_all(client, response(500, tqserve::json_error(std::string("request failed: ") + e.what())));
                    tqnet::close(client);
                }
                idle.touch();
                --inflight;
            }).detach();
        } catch (...) { idle.touch(); --inflight; tqnet::close(client); }
    }
    for (; inflight > 0;) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return 0;  // unwinds model first, then listener closes last
}
#endif

} // namespace

void observe_result(const std::shared_ptr<tqserve::Monitor::Request> & observation, const tqserve::DecodeResult & result) {
    if (!observation) return;
    if (!result.error.empty()) { observation->finish("failed"); return; }
    observation->timings(result.prompt_tokens, result.completion_tokens, result.prefill_ms, result.decode_ms,
                         result.draft_n, result.draft_accepted);
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--version") { std::printf("tqserve %s\n", TQLLM_COMMIT); return 0; }  // the engine commit (/health "engine")
    tqllm::hold_std_fds();
    tqllm::check_env_flags("tqserve");
#if TQLLM_WITH_CUDA || TQLLM_WITH_DEVICE_TELEMETRY
    tqserve::free_mb_probe() = [] {  // device runtime only: Metal has no free-memory query, and a fake "0 MB" misled (issue #24)
        return tqllm::driver_free_bytes() >> 20;
    };
#endif
    std::string model_dir, model_path, tokenizer_path, host = "127.0.0.1", name = "tqllm";
    std::string system;  // none by default, like the Qwen3.5/3.8 chat template (--system sets one)
    std::string api_key;
    std::vector<tqserve::Peer> peers;  // --peer: other boxes this front door routes requests to
    std::string state_host; uint16_t state_port = 0;  // --state-listen HOST:PORT: the internal conversation-state listener (link address)
    std::vector<tqserve::Peer> state_peers;  // --state-peer HOST:PORT: the only listeners this box fetches states from
    uint32_t monitor_port = 0;
    bool reasoning = false;
    bool reasoning_set = false;  // --reasoning given
    bool effort_set = false;  // --reasoning-effort given (else a model may keep its own default)
    std::string effort = "xhigh";  // default reasoning_effort when a request does not set one
    int32_t thinking_budget = -1;  // default reasoning budget (llama.cpp --reasoning-budget): -1 unlimited, 0 end immediately, N tokens
    std::string budget_message;    // text forced before the end-of-thinking tag when the budget runs out (default none)
    bool budget_message_set = false;
    uint32_t answer_reserve = 8192;  // with a thinking budget, max_tokens is raised to at least budget + this, so the answer is not cut off
    uint32_t port = 8086, context = 2048, max_tokens = 32768, np = 1;  // 32768: the tqllm launcher's default (#164)
    uint64_t idle_exit_seconds = 0;
    std::string mmproj;
    bool use_jinja = true;  // llama.cpp default: render the prompt with the model's Jinja chat template; --no-jinja = native Qwen layout
    std::string template_file, template_kwargs_text;
    int image_min_tokens = -1, image_max_tokens = -1;
    int64_t vision_cache_mb = -1;  // -1 = auto from post-load spare host RAM, 0 = off, >0 = explicit MiB
    tqllm::EngineOptions engine;
    bool no_auto_draft = false;  // --no-auto-draft / --drafter mtp: never attach the default drafter (auto_drafter.hpp)
    bool drafter_keep_mtp = true;  // --drafter auto (default): the MTP head stays loaded beside the default DFlash2
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() -> std::string {
                if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
                return argv[i];
            };
            if (arg == "--help" || arg == "-h") { usage(); return 0; }
            if (arg == "--list-flags") {  // every TQLLM_* flag from config/flags.yaml (kind, default, what it does)
                static const char * kinds[] = {"env", "debug", "retired"};
                for (const auto & f : tqllm::flags::ALL)
                    std::printf("%-28s %-12s %-28s %s%s%s\n", f.name, kinds[int(f.kind)], f.def, f.doc,
                                *f.replaced_by ? "  -> use " : "", f.replaced_by);
                return 0;
            }
            if (arg == "--list-kv") {  // registered KV-cache formats with size, scratch need and provenance (Qwen3.8 27B: 16 attention layers, 4 kv heads, head_dim 256)
#if TQLLM_WITH_CUDA
                std::fputs(tqllm::kv_format_listing(16, 4, 256).c_str(), stdout);
#endif
                std::printf("\nKV stores (--kv-store):\n");
                for (const auto & n : tqllm::kv_store_names())
                    std::printf("  %-8s %s\n", n.c_str(), tqllm::kv_store_policy(n)->summary());
                return 0;
            }
            else if (arg == "--model-dir") model_dir = value();
            else if (arg == "--model") model_path = value();
            else if (arg == "--tokenizer") tokenizer_path = value();
            else if (arg == "--host") host = value();
            else if (arg == "--port") port = static_cast<uint32_t>(std::stoul(value()));
            else if (arg == "--context") context = static_cast<uint32_t>(std::stoul(value()));
            else if (arg == "--max-tokens") max_tokens = static_cast<uint32_t>(std::stoul(value()));
            else if (arg == "--temperature" || arg == "--temp") tqserve::sampling_defaults().temperature = std::stof(value());
            else if (arg == "--top-p") tqserve::sampling_defaults().top_p = std::stof(value());
            else if (arg == "--top-k") tqserve::sampling_defaults().top_k = std::stoi(value());
            else if (arg == "--reasoning") {
                const std::string setting = value();
                if (setting != "on" && setting != "off") throw std::invalid_argument("--reasoning must be on or off");
                reasoning = setting == "on";
                reasoning_set = true;
            }
            else if (arg == "--system") system = value();
            else if (arg == "--name") name = value();
            else if (arg == "--reasoning-effort") { effort = value(); effort_set = true; }
            else if (arg == "--reasoning-budget" || arg == "--thinking-budget") {
                thinking_budget = std::stoi(value());
                if (thinking_budget < -1) throw std::invalid_argument("reasoning budget must be >= -1");
            }
            else if (arg == "--reasoning-budget-message") { budget_message = value(); budget_message_set = true; }
            else if (arg == "--reasoning-answer-reserve") answer_reserve = static_cast<uint32_t>(std::stoul(value()));
            else if (arg == "--jinja") use_jinja = true;
            else if (arg == "--no-jinja") use_jinja = false;
            else if (arg == "--chat-template-file") template_file = value();
            else if (arg == "--chat-template-kwargs") template_kwargs_text = value();
            else if (tqllm::parse_engine_option(argc, argv, i, engine)) continue;
            else if (arg == "--draft-max" || arg == "--draft") tqserve::serve_options().draft_max = std::clamp(std::stoi(value()), 1, 15);
            else if (arg == "--repeat-limit") tqserve::serve_options().repeat_limit = static_cast<uint32_t>(std::stoul(value()));
            else if (arg == "--idle-exit-seconds") {
                const auto input = value(); size_t consumed = 0;
                if (input.empty() || input[0] == '-') throw std::invalid_argument("--idle-exit-seconds must be >= 0");
                const auto v = std::stoull(input, &consumed);
                if (consumed != input.size()) throw std::invalid_argument("--idle-exit-seconds must be an integer >= 0");
                idle_exit_seconds = static_cast<uint64_t>(v);
            }
            else if (arg == "--presence-penalty") tqserve::sampling_defaults().presence_penalty = std::stof(value());
            else if (arg == "--repeat-penalty") tqserve::sampling_defaults().repeat_penalty = std::stof(value());
            else if (arg == "--frequency-penalty") tqserve::sampling_defaults().frequency_penalty = std::stof(value());
            else if (arg == "--np") np = static_cast<uint32_t>(std::stoul(value()));
            else if (arg == "--no-auto-draft") no_auto_draft = true;
            else if (arg == "--drafter") {
                const std::string v = value();
                if (v == "mtp") no_auto_draft = true; else if (v == "dflash2") drafter_keep_mtp = false;
                else if (v != "auto") { std::cerr << "--drafter: auto, dflash2 or mtp\n"; return 2; }
            }
            else if (arg == "--mmproj") mmproj = value();
            else if (arg == "--image-min-tokens") image_min_tokens = std::stoi(value());
            else if (arg == "--image-max-tokens") image_max_tokens = std::stoi(value());
            else if (arg == "--vision-cache-mb") {
                const auto input = value();
                if (input == "auto") {
                    vision_cache_mb = -1;
                } else {
                    size_t consumed = 0;
                    if (input.empty() || !std::isdigit(static_cast<unsigned char>(input[0])))
                        throw std::invalid_argument("--vision-cache-mb must be auto or an integer >= 0");
                    const auto v = std::stoull(input, &consumed);
                    if (consumed != input.size() || v > 65536u) throw std::invalid_argument("--vision-cache-mb must be auto or 0..65536");
                    vision_cache_mb = int64_t(v);
                }
            }
            else if (arg == "--monitor-port") {
                const auto input = value(); size_t consumed = 0;
                const auto v = std::stoul(input, &consumed);
                if (!v || v > 65535 || consumed != input.size()) throw std::invalid_argument("monitor port must be 1..65535");
                monitor_port = static_cast<uint32_t>(v);
            }
            else if (arg == "--peer") {
                tqserve::Peer p;
                if (!tqserve::parse_peer(value(), p)) throw std::invalid_argument("--peer takes http://HOST:PORT");
                peers.push_back(p);
            }
            else if (arg == "--state-listen") {
                tqserve::Peer p;
                if (!tqserve::parse_peer(value(), p)) throw std::invalid_argument("--state-listen takes HOST:PORT (the link address, never the API port)");
                state_host = p.host; state_port = p.port;
            }
            else if (arg == "--state-peer") {
                tqserve::Peer p;
                if (!tqserve::parse_peer(value(), p)) throw std::invalid_argument("--state-peer takes HOST:PORT");
                state_peers.push_back(p);
            }
            else if (arg == "--api-key") api_key = value();
            else if (arg == "--api-key-file") {
                std::ifstream key_file(value());
                if (!key_file) throw std::runtime_error("cannot read API key file");
                api_key = tqserve::read_api_key(key_file);
                if (api_key.empty()) throw std::runtime_error("API key file is empty");
            }
            else if (arg == "--enable-mongrel-kv-dir" || arg == "--allow-mongrel-kv-inline" ||
                     arg == "--allow-mongrel-kv-export" || arg == "--mongrel-kv-max-page-bytes" ||
                     arg == "--mongrel-kv-hmac-key-file" || arg == "--mongrel-kv-base-fingerprint" ||
                     arg == "--mongrel-kv-system-prompt-sha256" || arg == "--mongrel-kv-require-manifest" ||
                     arg == "--mongrel-kv-immutable-path-cache") {
#if !TQLLM_ENABLE_MONGRELKV
                throw std::invalid_argument(arg + ": built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)");
#else
                auto & mk = tqserve::serve_options().mongrel_kv;
                if (arg == "--enable-mongrel-kv-dir") mk.allowed_page_dirs.push_back(value());
                else if (arg == "--allow-mongrel-kv-inline") mk.allow_inline_pages = true;
                else if (arg == "--allow-mongrel-kv-export") mk.allow_export = true;
                else if (arg == "--mongrel-kv-immutable-path-cache") mk.immutable_path_cache = true;
                else if (arg == "--mongrel-kv-max-page-bytes") tqserve::parse_mongrelkv_max_page_bytes_cli(value(), mk);
                else if (arg == "--mongrel-kv-hmac-key-file") {
                    if (!mk.hmac_key.empty()) throw std::invalid_argument("--mongrel-kv-hmac-key-file specified more than once");
                    const auto err = mk.load_hmac_key_file(value());
                    if (!err.ok()) throw std::invalid_argument("--mongrel-kv-hmac-key-file: " + err.message);
                } else if (arg == "--mongrel-kv-base-fingerprint") {
                    const auto err = mk.load_base_fingerprint_file(value());
                    if (!err.ok()) throw std::invalid_argument("--mongrel-kv-base-fingerprint: " + err.message);
                } else if (arg == "--mongrel-kv-system-prompt-sha256") {
                    mk.expected_system_prompt_sha256 = value();
                    mk.require_system_prompt_sha256 = true;
                } else if (arg == "--mongrel-kv-require-manifest") {
                    mk.require_manifest = true;
                    mk.require_checksum = true;
                }
#endif
            } else { usage(); return 2; }
        }
#if TQLLM_ENABLE_MONGRELKV
        if (const char * env_key = std::getenv("TQLLM_MONGREL_KV_HMAC_KEY"); env_key && *env_key) {
            auto & mk = tqserve::serve_options().mongrel_kv;
            if (!mk.hmac_key.empty()) {
                throw std::invalid_argument("specify either --mongrel-kv-hmac-key-file or TQLLM_MONGREL_KV_HMAC_KEY, not both");
            }
            mk.hmac_key.assign(reinterpret_cast<const uint8_t *>(env_key),
                               reinterpret_cast<const uint8_t *>(env_key) + std::strlen(env_key));
        }
        if (const auto mk_err = tqserve::serve_options().mongrel_kv.validate_startup_policy(); !mk_err.ok()) {
            throw std::invalid_argument(mk_err.message);
        }
#endif
        if (!model_dir.empty()) {
            if (model_path.empty()) model_path = model_dir + "/weights.tqbin";
            if (tokenizer_path.empty()) tokenizer_path = model_dir + "/tokenizer.tqtok";
        }
        tokenizer_path = tqllm::tokenizer_for(model_path, tokenizer_path);
        if (model_path.empty() || tokenizer_path.empty() || port == 0 || port > 65535 || context == 0 || max_tokens == 0 || name.empty() || np == 0 || np > 128) {
            usage();
            return 2;
        }
        if (state_port || !state_peers.empty()) {
            if (const std::string why = tqserve::state_key_problem(api_key); !why.empty()) throw std::invalid_argument(why);
        }
        if (state_port && (np < 2 || !engine.prompt_cache)) throw std::invalid_argument("--state-listen needs --np N (N > 1) and --prompt-cache on");
        if (state_port && state_port == port && (state_host == host || state_host == "0.0.0.0" || host == "0.0.0.0"))
            throw std::invalid_argument("--state-listen must not be the API address");

        // the pictures' encoder and the embedding model load without a tqllm::Model, so the limit starts here
        (void) tqllm::engines();
        const tqllm::VramBudget vram_budget(size_t(std::max(0L, engine.vram_budget_mb)) << 20);
#if TQLLM_WITH_CUDA
        {   // before any weights are read: a card this build has no code for stops here, with the way out
            int current = 0, visible = 0;
            if (cudaGetDevice(&current) == cudaSuccess && cudaGetDeviceCount(&visible) == cudaSuccess)
                tqllm::require_gpu_code(tqllm::cards_in_use(current, visible, engine.split_layers, engine.split_tp,
                                                            engine.tp_explicit || engine.tp_world > 1, int(engine.split_at.size())));
            else (void) cudaGetLastError();
        }
#endif
        std::cerr << "tqserve: loading model from " << model_path << "\n";
        tqllm::Tokenizer tokenizer;
        tokenizer.load(tokenizer_path);
#if TQLLM_WITH_CUDA
        if (tqllm::PplxEmbedder::is_embedding_gguf(model_path)) return serve_embeddings(model_path, tokenizer, host, port, name, api_key, engine, idle_exit_seconds);
#endif
        if (tokenizer.encode("</mm:think>").size() == 1) {  // MiniMax-M3: its own thinking tags; the answer follows the end tag
            auto & so = tqserve::serve_options();
            so.think_open = "<mm:think>"; so.think_close = "</mm:think>"; so.think_off = "</mm:think>";
        }
        if (tokenizer.encode("<|content_thinking|>").size() == 1) {  // Inkling-2: thinking message, then the answer message
            auto & so = tqserve::serve_options();
            // thinking off: the prompt opens the answer's text message (Inkling-2 has only effort levels, and at "none"
            // it still writes a thinking message), as its template writes an earlier turn without reasoning; with tools
            // the turn is the model's (it may open with a call)
            so.think_open = "<|content_thinking|>"; so.think_close = "<|end_message|>";
            so.think_off = "<|message_model|><|content_text|>"; so.think_off_without_tools = true; so.think_off_ends_at_close = true;
            if (!effort_set) effort = "high";  // the checkpoint's default level (0.9), not xhigh (0.99)
            if (!reasoning_set) reasoning = true;  // the template always opens a thinking message
            so.keep_high = true;
        }
        tqserve::detect_gemma_thinking(tokenizer, tqserve::serve_options());
        if (tokenizer.special_id("[THINK]") != ~0u && tokenizer.special_id("[/THINK]") != ~0u &&
            tokenizer.special_id("[TOOL_CALLS]") != ~0u &&
            tokenizer.special_id("[ARGS]") != ~0u) {  // Mistral Tekken v15 (NemoChonk): [THINK]/[/THINK], [TOOL_CALLS]/[ARGS]
            auto & so = tqserve::serve_options();
            so.think_open = "[THINK]";
            so.think_close = "[/THINK]";
            so.think_off = "[THINK][/THINK]";
            so.think_off_without_tools = true;  // with tools, the model may open directly with [TOOL_CALLS]
            so.mistral_tools = true;
        }
        if (tokenizer.special_id("<|start|>") != ~0u &&
            tokenizer.special_id("<|message|>") != ~0u &&
            tokenizer.special_id("<|eom|>") != ~0u &&
            tokenizer.special_id("<|eot|>") != ~0u &&
            tokenizer.special_id("<|patch|>") != ~0u) {  // Muse-Glimmer-1.5: to=self / to=user channel tokens
            auto & so = tqserve::serve_options();
            so.muse_channels = true;
            so.verbatim_effort = true;
            so.think_off_without_tools = true;
            so.think_open = " to=self<|message|>";
            so.think_close = "<|eom|><|start|>assistant to=user<|message|>";
            so.think_off = " to=user<|message|>";
            if (!budget_message_set) budget_message = "\nBudget reached; state final results in 5 brief lines.";
        }
        std::string plugins_json;  // /health "plugins" (only when --plugin was given)
#if !TQLLM_WITH_CUDA
        if (!engine.plugins.empty()) throw std::runtime_error("--plugin (weight-format plugins) needs a CUDA build");
#else
        for (const auto & path : engine.plugins) {  // before the model: its matrices load with the plugin formats
            const auto info = tqllm::load_plugin(path);
            auto list = [](const std::vector<std::string> & v) { std::string s; for (const auto & x : v) s += (s.empty() ? "\"" : ",\"") + x + "\""; return "[" + s + "]"; };
            plugins_json += std::string(plugins_json.empty() ? "" : ",") + "{\"path\":\"" + path + "\",\"formats\":" + list(info.formats) +
                            ",\"patches\":" + list(info.patches) + ",\"skipped\":" + list(info.skipped) + "}";
            for (const auto & p : info.patches) if (p.find("(not exact)") != std::string::npos) engine.inexact_patches.push_back(p.substr(0, p.find(" (not exact)")));
            std::cerr << "tqserve: plugin " << path << ": " << info.formats.size() << " format(s), " << info.patches.size() << " patch(es)"
                      << (info.skipped.empty() ? "" : ", " + std::to_string(info.skipped.size()) + " skipped (another GPU)") << "\n";
        }
#endif
        ListenerGuard listener;  // declared before vis/model/embedders so the port stays bound until GPU/RAM teardown finishes
        tqserve::Vision vis;
#if !(TQLLM_WITH_CUDA || TQLLM_WITH_VISION)
        if (!mmproj.empty()) throw std::runtime_error("--mmproj (image input) is not enabled in this build");
#else
        struct VisionGuard {
            tqserve::Vision & v;
            ~VisionGuard() noexcept {
                if (tqserve::vision() == &v) tqserve::vision() = nullptr;
                v.enc.reset();
                if (v.stream) { (void)cudaStreamDestroy(v.stream); v.stream = nullptr; }
            }
        } vis_guard{vis};
        bool vision_optional = false;  // found inside a text model's folder, not asked for: a fault there must not stop the server
        if (mmproj.empty() && (!engine.split_layers || engine.tp_rank == 0)) {
            if (tqllm::has_nemochonk_embedded_vision(model_path)) {
                mmproj = model_path;
                vision_optional = true;
            } else if (tqllm::has_muse_embedded_vision(model_path)) {
                mmproj = model_path;
            } else {
                const std::filesystem::path mp(model_path);
                if (mp.extension() == ".gguf") {
                    std::error_code ec;
                    const std::filesystem::path dir = mp.parent_path();
                    if (!dir.empty() && std::filesystem::is_directory(dir, ec)) {
                        try {
                            const auto hdr = tqllm::gguf_open(model_path, tqllm::GgufDialect::Metadata);
                            if (hdr.has("general.architecture") && hdr.str("general.architecture") == "muse-glimmer") {
                                std::vector<std::filesystem::path> cands;
                                for (const auto & ent : std::filesystem::directory_iterator(dir, ec)) {
                                    if (!ent.is_regular_file(ec)) continue;
                                    const std::string fn = ent.path().filename().string();
                                    if (fn.rfind("mmproj", 0) == 0 && ent.path().extension() == ".gguf")
                                        cands.push_back(ent.path());
                                }
                                std::sort(cands.begin(), cands.end());
                                for (const auto & c : cands) {
                                    try {
                                        const auto chdr = tqllm::gguf_open(c.string(), tqllm::GgufDialect::Metadata);
                                        if (tqllm::mmproj_projector_type(chdr) == "muse_glimmer") {
                                            mmproj = c.string();
                                            break;
                                        }
                                    } catch (...) {}
                                }
                            }
                        } catch (...) {}
                    }
                }
            }
        }
        if (!mmproj.empty() && (!engine.split_layers || engine.tp_rank == 0)) try {  // only the serving rank encodes; fit after its allocation
            if (cudaStreamCreateWithFlags(&vis.stream, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("cannot create the vision stream");
            vis.enc = tqllm::VisionEncoder::load(mmproj, vis.stream);
            if (image_min_tokens > 0 || image_max_tokens > 0)
                vis.enc->set_token_limits(image_min_tokens, image_max_tokens);
            auto resolve_vis_tok = [&](const char * tok_str) -> uint32_t {
                const uint32_t sid = tokenizer.special_id(tok_str);
                if (sid != ~0u) return sid;
                const auto enc = tokenizer.encode(tok_str);
                if (enc.size() != 1) throw std::runtime_error(std::string("tokenizer has no ") + tok_str + " token");
                return enc[0];
            };
            vis.pad_id = resolve_vis_tok(vis.enc->pad_token());
            if (const char * st = vis.enc->image_start_token(); st && *st) vis.start_id = resolve_vis_tok(st);
            if (const char * et = vis.enc->image_end_token(); et && *et) vis.end_id = resolve_vis_tok(et);
            tqserve::vision() = &vis;
            std::cerr << "tqserve: vision encoder " << mmproj << " (" << vis.enc->min_tokens() << ".." << vis.enc->max_tokens()
                      << " tokens per image)\n";
        } catch (const std::exception & e) {
            if (!vision_optional) throw;
            std::cerr << "tqserve: warning: image input is off, the model folder's vision part cannot be used: " << e.what() << "\n";
            tqserve::vision() = nullptr;
            vis.enc.reset();
            if (vis.stream) (void)cudaStreamDestroy(vis.stream);
            vis.stream = nullptr;
            mmproj.clear();
        }
        engine.has_mmproj = !mmproj.empty();
        if (vis.enc) engine.image_bytes = vis.enc->largest_encode_bytes();
#endif
#if defined(__GLIBC__)
        // loading allocates and frees ~17 GB of large host buffers per load (tensor reads, repacks): by default each comes
        // back from the kernel as fresh pages (page faults + zeroing: 10 of a 60 s 27B load on a 3090, 11-02); keep freed
        // blocks for reuse while loading, then hand the heap back
        mallopt(M_MMAP_THRESHOLD, 1 << 30);
        mallopt(M_TRIM_THRESHOLD, 1 << 30);
#endif
        const bool is_gguf = model_path.size() > 5 && model_path.compare(model_path.size() - 5, 5, ".gguf") == 0;
        // header first; only a tqSense file needs the tensor table here (an RCO type-42 GGUF has none of its keys, #225)
        std::unique_ptr<tqllm::GgufFile> gf_opt;
        bool is_tqsense_file = false;
        std::string model_arch;
        if (is_gguf) {
            const auto hdr = tqllm::gguf_open(model_path, tqllm::GgufDialect::Metadata);
            is_tqsense_file = tqllm::is_tqsense(hdr);
            if (is_tqsense_file) gf_opt = std::make_unique<tqllm::GgufFile>(tqllm::gguf_open(model_path));
            const std::string arch = hdr.has("general.architecture") ? hdr.str("general.architecture") : std::string{};
            model_arch = arch;
            const std::string hkey = arch + ".embedding_length";
            const uint32_t hidden = hdr.has(hkey) ? uint32_t(hdr.num(hkey)) : 0;
            const bool fitq = tqllm::fitq::is_fitq_source(model_path);
#if TQLLM_WITH_CUDA || TQLLM_WITH_VISION
            const bool images = bool(vis.enc);
#else
            const bool images = false;
#endif
#if defined(__APPLE__)
            constexpr bool gguf_drafter = false;  // the Mac engine reads a DFlash2 folder (-md FOLDER), not the GGUF
#else
            constexpr bool gguf_drafter = true;
#endif
            const auto wanted = [&](bool with_images) {
                return tqllm::auto_drafter_wanted(arch, hidden, !engine.draft_model.empty(), engine.native_mtp, no_auto_draft, np, fitq, with_images, !drafter_keep_mtp,
                                                  gguf_drafter);
            };
            if (wanted(images)) {
                const auto & f = *tqllm::auto_drafter_for(arch, hidden);
                if (auto d = tqllm::auto_drafter_path(model_path, f); !d.empty()) {
                    engine.draft_model = d;
                    engine.draft_keep_mtp = drafter_keep_mtp;
                    std::cerr << "tqserve: drafting with DFlash2 " << d << (drafter_keep_mtp ? " (auto: sampled policy chosen after GPU sizing)" : "")
                              << " (--drafter auto|dflash2|mtp to change)\n";
                }
            } else if (!gguf_drafter && !drafter_keep_mtp && engine.draft_model.empty() && tqllm::auto_drafter_for(arch, hidden)) {
                std::cerr << "tqserve: --drafter dflash2: on a Mac the DFlash2 drafter must be a folder, give it with -md FOLDER; serving without it\n";
            } else if (images && wanted(false)) {
                std::cerr << "tqserve: image input is on: the model's own MTP head drafts (--drafter dflash2: faster text, but image requests are refused)\n";
            } else if (engine.draft_model.empty() && !no_auto_draft && tqllm::auto_drafter_arch_known(arch) &&
                       !tqllm::auto_drafter_for(arch, hidden)) {
                std::cerr << "tqserve: no default DFlash2 drafter for this model size (" << arch << ", hidden " << hidden
                          << "): serving with the model's own drafting\n";
            }
        } else {
            model_arch = tqllm::hf_folder_arch(model_path);
        }
#if TQLLM_WITH_CUDA
        {  // GPU memory shared with the CPU (GB10): refuse a load that cannot fit beside another model process (.44, 11-08)
            int dev = 0, integrated = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
            std::ifstream mi("/proc/meminfo");
            const std::string meminfo((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
            if (integrated && !meminfo.empty()) {
                uint64_t need = tqllm::model_files_bytes(model_path) + tqllm::model_files_bytes(engine.draft_model);
                if (model_arch == "deepseek41" || model_arch == "nemochonk") {  // streams Engram + banks experts: count only what must stay resident
                    const auto full = tqllm::gguf_open(model_path);
                    uint64_t nvme_streamed = 0, banked_routed = 0;
                    for (const auto & [name, t] : full.tensors) {
                        const int c = tqllm::ds41_stream_class(name, uint32_t(t.type));
                        if (c == 1) nvme_streamed += t.bytes;
                        else if (c == 2) banked_routed += t.bytes;
                    }
                    need = tqllm::streaming_resident_need(tqllm::model_files_bytes(model_path), nvme_streamed,
                                                        banked_routed) +
                           tqllm::model_files_bytes(engine.draft_model);
                }
                const std::string why = tqllm::unified_memory_refusal(tqllm::meminfo_available(meminfo), need);
                if (!why.empty()) throw std::runtime_error(why);
            }
        }
#endif
        // a tqSense file's modes; its embedding modes allocate after the chat engine's memory fit (their add-ons in BF16,
        // the dequantised weight scratch and one pass of activations), so the fit leaves that much free on top of -fitt
        std::vector<tqllm::TqSenseMode> tq_modes;
        if (is_tqsense_file) {
            const auto & gf = *gf_opt;
            tq_modes = tqllm::tqsense_modes(gf);
            uint64_t bytes = 0;
            for (const auto & m : tq_modes) {
                if (m.kind != "embedding") continue;
                for (const auto & [base, ab] : m.lora)
                    for (const auto * n : {&ab.first, &ab.second}) {
                        uint64_t e = 1;
                        for (auto d : gf.tensors.at(*n).ne) e *= d;
                        bytes += 2 * e;
                    }
                bytes += uint64_t(2) << 30;  // scratch and activations of a 12K-token pass (9B: ~1.5 GB)
            }
            if (bytes) {
                const long mb = long(bytes >> 20);
                engine.fit_target_mb = (engine.fit_target_mb < 0 ? 768 : engine.fit_target_mb) + mb;
                std::cerr << "tqserve: tqSense embedding modes: the memory fit keeps " << mb << " MiB more free for them\n";
            }
        }
        const uint32_t per_slot_context = engine.kv_unified ? context : context / np;
        engine.kv_compact_idle = peers.empty();
        const auto model_ptr = std::make_unique<tqllm::Model>(model_path, tokenizer_path, per_slot_context, int(np), engine);
#if TQLLM_WITH_CUDA || TQLLM_WITH_VISION
        if (vis.enc && uint32_t(vis.enc->embd()) != model_ptr->hidden_size())
            throw std::runtime_error("--mmproj output width " + std::to_string(vis.enc->embd()) +
                                     " does not match model hidden width " + std::to_string(model_ptr->hidden_size()));
#endif
#if defined(__GLIBC__)
        malloc_trim(0);
#endif
#if TQLLM_WITH_CUDA || TQLLM_WITH_VISION
        if (vis.enc) {
            vis.max_cache_bytes = tqllm::vision_cache_budget_bytes(
                tqllm::host_available_ram_bytes(), tqllm::host_ram_bytes(), vision_cache_mb);
            if (vis.max_cache_bytes > 0) {
                std::cerr << "tqserve: vision cache " << (vis.max_cache_bytes >> 20) << " MiB"
                          << (vision_cache_mb < 0 ? " (auto)\n" : " (--vision-cache-mb)\n");
            } else {
                std::cerr << "tqserve: vision cache off"
                          << (vision_cache_mb == 0 ? " (--vision-cache-mb 0)\n" : " (auto, low host RAM)\n");
            }
        }
#else
        (void) vision_cache_mb;
#endif
        const uint32_t slot_context = model_ptr->context();  // the memory fit may have halved it
        tqllm::Model & model = *model_ptr;
        // a tqSense model: its causal modes are adapters 0 .. (start at 0: a request without "mode" runs the base), its
        // embedding modes serve POST /v1/embeddings over the engine's own base matrices
#if TQLLM_WITH_CUDA
        std::map<std::string, std::unique_ptr<tqllm::PplxEmbedder>> embedders;
#endif
        {  // --lora: request defaults (ids in load order)
            auto & ld = tqserve::lora_defaults();
            const auto & modes = tq_modes;
            for (const auto & m : modes) {
                if (m.kind != "causal") { ld.modes.push_back({m.name, -1, 1.f}); continue; }
                ld.modes.push_back({m.name, int(ld.paths.size()), m.scale});
                ld.paths.push_back("tqsense:" + m.name);
                ld.scales.push_back(0.f);
            }
            for (size_t i = 0; i < engine.lora.size(); ++i) ld.paths.push_back(engine.lora[i]), ld.scales.push_back(engine.lora_init(i));
            if (model_ptr->lora_count() != int(ld.paths.size()))
                throw std::runtime_error("the engine loaded " + std::to_string(model_ptr->lora_count()) + " adapters for " + std::to_string(ld.paths.size()) +
                                         " modes and --lora files");
            for (const auto & m : modes) {
                if (m.kind != "embedding") continue;
#if TQLLM_WITH_CUDA
                const auto t0 = std::chrono::steady_clock::now();
                tqllm::TqSenseEmbed te{m.name, [&model = *model_ptr](const std::string & n, tqllm::WeightView & v) { return model.weight_view(n, v); }};
                const tqllm::PplxEmbedOptions eopt{engine.exact, engine.prefill_fp8};
                auto e = tqllm::PplxEmbedder::load(model_path, 0, tqllm::PplxEmbedder::Mode::fast, &te, &eopt);
                std::vector<tqllm::EmbedInput> warm;
                warm.push_back(tqllm::embed_document_input(tokenizer, e->prompt(), {"Warm-up document.", "Second chunk."}));
                e->embed_many(warm);
                std::cerr << "tqserve: mode " << m.name << ": embeddings (dim " << e->dim() << ", POST /v1/embeddings) ready in "
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";
                embedders[m.name] = std::move(e);
#else
                throw std::runtime_error("tqSense embedding mode " + m.name + " needs a CUDA build");
#endif
            }
            if (!modes.empty()) {
                std::string list = "base";
                for (const auto & m : modes) list += ", " + m.name + " (" + m.kind + ")";
                std::cerr << "tqserve: tqSense modes: " << list << "; a request picks one with \"mode\"\n";
            }
        }
        if (engine.split_layers && engine.tp_rank > 0) {  // --split layer: this rank follows rank 0's server
            std::fprintf(stderr, "tqserve: --split layer rank %d loaded; following rank 0\n", engine.tp_rank);
            model.follow();
            return 0;
        }
        std::unique_ptr<tqserve::Monitor> monitor;
        std::unique_ptr<tqserve::MonitorServer> monitor_server;
        {
            tqnet::startup();
            char hostname[256]{};
            if (::gethostname(hostname, sizeof(hostname) - 1) != 0) hostname[0] = '\0';
            std::string pci, dev_name;
            uint64_t dev_total_bytes = 0;
#if TQLLM_WITH_CUDA || TQLLM_WITH_DEVICE_TELEMETRY
            int device = 0;
            if (cudaGetDevice(&device) == cudaSuccess) {
                auto bounded = [](const char * s, size_t cap) { return std::string(s, size_t(std::find(s, s + cap, '\0') - s)); };
                char buf[32]{};
                if (cudaDeviceGetPCIBusId(buf, sizeof(buf), device) == cudaSuccess) pci = bounded(buf, sizeof(buf));
                else (void) cudaGetLastError();
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
                    dev_name = bounded(prop.name, sizeof(prop.name));
                    dev_total_bytes = uint64_t(prop.totalGlobalMem);
                } else (void) cudaGetLastError();
            } else (void) cudaGetLastError();
#endif
            monitor = std::make_unique<tqserve::Monitor>(tqserve::Monitor::Info{name, TQLLM_COMMIT, hostname, pci, slot_context, np});
            std::vector<std::string> peer_labels;
            for (const auto & peer : peers) peer_labels.push_back(peer.host + ":" + std::to_string(peer.port));
            std::vector<tqserve::Monitor::ClusterDevice> devices;
            if (const auto rank_devs = model.rank_devices(); !rank_devs.empty()) {
                devices.reserve(rank_devs.size());
                for (const auto & rd : rank_devs) {
                    tqserve::Monitor::ClusterDevice entry;
                    entry.rank = rd.rank; entry.bus = rd.bus; entry.host = rd.host; entry.name = rd.name;
                    entry.layer_start = rd.layer_start; entry.layer_end = rd.layer_end;
                    if (rd.total_bytes > 0) entry.total_bytes = double(rd.total_bytes);
                    if (entry.rank == engine.tp_rank) {
                        if (entry.bus.empty()) entry.bus = pci;
                        if (entry.name.empty()) entry.name = dev_name;
                        if (entry.host.empty()) entry.host = hostname;
                        if (!entry.total_bytes && dev_total_bytes > 0) entry.total_bytes = double(dev_total_bytes);
                    }
                    devices.push_back(std::move(entry));
                }
            } else if (!pci.empty()) {
                devices.push_back({engine.tp_rank, pci, std::nullopt, std::nullopt, dev_name, std::nullopt,
                                   dev_total_bytes > 0 ? std::optional<double>(double(dev_total_bytes)) : std::nullopt, hostname});
            }
            std::vector<tqserve::MonitorHost::DeviceTarget> local_targets;
            if (!pci.empty()) local_targets.push_back({pci, dev_name});
            for (const auto & d : devices)
                if (!d.bus.empty() && tqserve::is_local_host(hostname, d.host)) local_targets.push_back({d.bus, d.name});
            monitor->cluster(std::move(peer_labels), std::move(devices));
            monitor_server = std::make_unique<tqserve::MonitorServer>(
                *monitor, host, uint16_t(monitor_port), api_key, std::move(local_targets),
                uint16_t(port), monitor_port && monitor_port != port, dev_name, pci);
            std::cerr << "tqserve: tqChat  http://" << host << ':' << port << "/\n";
            std::cerr << "tqserve: monitor http://" << host << ':' << (monitor_port ? monitor_port : port) << "/monitor (read-only)\n";
        }
        std::unique_ptr<tqserve::Scheduler> scheduler;
        // the slot scheduler: np > 1, or one slot with --peer (the router reads the scheduler's slots and conversations)
        if (np > 1 || !peers.empty()) scheduler = std::make_unique<tqserve::Scheduler>(tokenizer, model, slot_context);
        // conversation states across boxes: the owner side (internal listener) and the fetch-vs-prefill rule of this box
        const std::string state_addr = state_port ? state_host + ":" + std::to_string(state_port) : std::string();
        static tqserve::LinkRate link_rate;
        static const int fetch_stall_ms = tqllm::debug_int("state_fetch_stall");
        if (state_port && scheduler) {
            const int sfd = bind_socket(state_host, state_port);
            if (sfd < 0) throw std::runtime_error("--state-listen: cannot bind " + state_addr);
            std::cerr << "tqserve: conversation states on " << state_addr << " (internal: fetch / ack only)\n";
            std::thread([sfd, &scheduler, &api_key] {
                for (;;) {
                    const int c = tqnet::accept(sfd);
                    if (c < 0) { if (!running.load(std::memory_order_relaxed)) return; continue; }
                    std::thread([c, &scheduler, &api_key] {
                        tqnet::set_recv_timeout(c, 10);
                        tqserve::Request rq; std::string err; int st = 400;
                        if (!receive_request(c, rq, err, st)) { send_all(c, response(st, tqserve::json_error(err))); tqnet::close(c); return; }
                        if (!tqserve::state_request_allowed(rq, api_key)) { send_all(c, response(401, tqserve::json_error("invalid API key"))); tqnet::close(c); return; }
                        try {
                            const auto j = tqllm::parse_json(std::string(rq.body.begin(), rq.body.end()));
                            if (rq.method == "POST" && rq.path == "/v1/state/fetch") {
                                std::vector<uint32_t> tokens;
                                if (const auto * t = j.get("tokens"); t && t->kind == tqllm::Json::Array) for (const auto & v : t->arr) { uint32_t id = 0; if (!tqserve::read_token_count(&v, id)) throw std::runtime_error("\"tokens\" must hold token ids"); tokens.push_back(id); }
                                const auto * e = j.get("entity"); const std::string entity = e && e->kind == tqllm::Json::String ? e->str : "";
                                const auto * mb = j.get("max_bytes"); const size_t max_bytes = mb && mb->kind == tqllm::Json::Number && mb->num >= 0 && mb->num < double(tqserve::kStateFetchMax) ? size_t(mb->num) : tqserve::kStateFetchMax;
                                const auto t0 = std::chrono::steady_clock::now();
                                auto blob = scheduler->on_engine([&](tqllm::Model & m) { return m.export_state_for(tokens, entity); });  // entity checked there
                                if (!blob) { send_all(c, response(404, tqserve::json_error("no kept state for this prompt"))); }
                                else if (tqllm::encoded_size(*blob) > std::min(max_bytes, tqserve::kStateFetchMax)) { send_all(c, response(413, tqserve::json_error("state above the fetch ceiling"))); }
                                else {
                                    const bool ok = tqserve::send_state(c, *blob, fetch_stall_ms);
                                    if (ok) scheduler->forget_held(blob->meta.tokens);  // the fetcher holds it now (its ack drops ours)
                                    if (tqllm::debug_on("park")) std::fprintf(stderr, "tqserve: lent conv %llu (%u positions)%s\n",
                                                                              (unsigned long long) blob->meta.conv, blob->meta.positions, ok ? "" : " NOT SENT");
                                    std::fprintf(stderr, "tqserve: state served: %u positions, %.1f MB in %.0f ms%s\n", blob->meta.positions, double(tqllm::encoded_size(*blob)) / 1048576.0,
                                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), ok ? "" : " (the fetcher went away)");
                                }
                            } else if (rq.method == "POST" && rq.path == "/v1/state/ack") {
                                const auto * cv = j.get("conv");
                                if (cv && cv->kind == tqllm::Json::Number && cv->num >= 0 && cv->num < 9007199254740992.0) { const uint64_t conv = uint64_t(cv->num); scheduler->on_engine([conv](tqllm::Model & m) { m.release_state(conv); return 0; }); }
                                send_all(c, response(200, "{}"));
                            } else send_all(c, response(404, tqserve::json_error("not found")));
                        } catch (const std::exception & ex) { send_all(c, response(400, tqserve::json_error(ex.what()))); }
                        tqnet::close(c);
                    }).detach();
                }
            }).detach();
        }
        // a follow-up whose kept state another box holds (owner = its state listener, positions = what it holds): fetch it
        // into this box's park when that is cheaper than prefilling those positions here; logged either way
        auto fetch_if_cheaper = [&](const tqserve::ChatRequest & req, const tqserve::Peer & owner, double held) {
            if (!scheduler || held <= 0) return;
            // the request carries this box's API key: only to a listener named with --state-peer, whoever suggested the address
            if (!tqserve::is_state_peer(state_peers, owner)) {
                std::fprintf(stderr, "tqserve: state owner %s:%u is not a --state-peer: ignored\n", owner.host.c_str(), unsigned(owner.port));
                return;
            }
            tqserve::DecodeResult tmp; uint32_t count = 0;
            const auto tokens = tqserve::prepare(tokenizer, req, slot_context, tmp, count);
            if (!tmp.error.empty()) return;
            const uint32_t local = scheduler->on_engine([&](tqllm::Model & m) { uint32_t b = 0; for (int s = 0; s < m.slots(); ++s) b = std::max(b, m.prefix_reuse(s, tokens)); return b; });
            const std::string who = owner.host + ":" + std::to_string(owner.port);
            if (held <= double(local) + 64) { std::fprintf(stderr, "tqserve: state fetch from %s skipped: this box already holds %u of ~%.0f positions\n", who.c_str(), local, held); return; }
            const double prefill = std::max(500.0, scheduler->prefill_tps());
            auto decide = [&](uint32_t positions, size_t bytes) {
                const double saved = positions > local ? double(positions - local) : 0.0, prefill_s = saved / prefill, fetch_s = double(bytes) / link_rate.get() + 0.02;
                const bool go = fetch_s < prefill_s;
                std::fprintf(stderr, "tqserve: state fetch from %s: %s (%u positions, local %u, %.1f MB at %.2f GB/s = %.0f ms vs prefill %.0f positions at %.0f tok/s = %.0f ms)\n",
                             who.c_str(), go ? "fetch" : "prefill", positions, local, double(bytes) / 1048576.0, link_rate.get() / 1e9, fetch_s * 1e3, saved, prefill, prefill_s * 1e3);
                return go;
            };
            auto adopt = [&](tqllm::StateBlob b) { return scheduler->on_engine([&](tqllm::Model & m) { return m.adopt_state(std::move(b)); }); };
            const auto r = tqserve::fetch_state(owner, tokens, "", api_key, link_rate, decide, adopt);
            if (r.ok) std::fprintf(stderr, "tqserve: state fetched from %s: %u positions, %.1f MB in %.0f ms (%.2f GB/s)\n", who.c_str(), r.positions,
                                   double(r.bytes) / 1048576.0, r.seconds * 1e3, r.seconds > 0 ? double(r.bytes) / r.seconds / 1e9 : 0.0);
            else if (r.why != "prefill is cheaper") std::fprintf(stderr, "tqserve: state fetch from %s failed: %s; prefilling here\n", who.c_str(), r.why.c_str());
        };
        std::atomic<int> inflight{0};
        std::mutex generation_mutex;
        listener.fd = bind_socket(host, static_cast<uint16_t>(port));
        if (listener.fd < 0) throw std::runtime_error("socket bind/listen failed (error " + std::to_string(tqnet::last_error()) + ")");
        tqserve::ServerLease server_lease;
        tqserve::before_context_lost_exit() = &tqserve::ServerLease::unlink_active_async_safe;
        if (tqserve::server_lease_host_eligible(host)) {
            std::string lease_err;
            const uint32_t requested_slot_ctx = std::max<uint32_t>(1u, engine.kv_unified ? context : context / np);
            const uint32_t active_slot_ctx = std::max<uint32_t>(1u, slot_context);
            const tqserve::ServerLeaseInfo lease_info{
                tqllm::os::process_id(), host, port, name, requested_slot_ctx, active_slot_ctx,
                engine.reduced_context_consented};
            if (!server_lease.try_write(tqserve::default_server_lease_dir(), lease_info, &lease_err) && !lease_err.empty()) {
                std::cerr << "tqserve: warning: could not write server lease: " << lease_err << "\n";
            }
        }
        std::signal(SIGINT, stop_server);
        std::signal(SIGTERM, stop_server);
#ifdef SIGPIPE
        std::signal(SIGPIPE, SIG_IGN);
#endif
    tqserve::TemplateEffortInfo template_te;
    std::string template_src;
    bool has_template = false;
    tqserve::PromptRenderer renderer;
    tqllm::Json default_kwargs;
    if (use_jinja || !template_file.empty()) {
        std::string src;
        if (!template_file.empty()) {
            std::ifstream tf(template_file, std::ios::binary);
            if (!tf) { std::cerr << "tqserve: cannot read " << template_file << "\n"; return 2; }
            src.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
        } else if (!model_path.empty()) {
            // the template is GGUF / Hugging Face metadata; a model file without any (a .tqfn manifest, weights.tqbin, a
            // plugin engine's file) or without tokenizer metadata (MiniMax-M3 from tools/minimax_convert.cpp) takes the
            // --tokenizer GGUF's
            auto metadata = [](const std::filesystem::path & p) {
                return std::filesystem::is_directory(p) || p.extension() == ".gguf" || p.extension() == ".fitq";
            };
            auto open_fallback = [](const std::filesystem::path & p) {
                return p.extension() == ".gguf" ? tqllm::gguf_open_shard(p.string(), tqllm::GgufDialect::Metadata)
                                                 : tqllm::gguf_open(p.string(), tqllm::GgufDialect::Metadata);
            };
            const bool own = metadata(model_path);
            if (own || metadata(tokenizer_path)) {
                const auto g = own ? tqllm::gguf_open(model_path, tqllm::GgufDialect::Metadata) : open_fallback(tokenizer_path);
                if (const auto it = g.kv.find("tokenizer.chat_template"); it != g.kv.end()) src = it->second.str;
            }
            if (src.empty() && own && tokenizer_path != model_path && metadata(tokenizer_path)) {
                const auto tg = open_fallback(tokenizer_path);
                if (const auto it = tg.kv.find("tokenizer.chat_template"); it != tg.kv.end()) src = it->second.str;
            }
        } else if (!model_dir.empty()) {
            std::ifstream tf(model_dir + "/chat_template.jinja", std::ios::binary);
            if (tf) src.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
        }
        if (src.empty()) {
            std::cerr << "tqserve: no chat template in the model (GGUF tokenizer.chat_template or <model-dir>/chat_template.jinja); using the native Qwen layout\n";
        } else {
            try {
                renderer = tqserve::model_chat_parts_renderer(src, tokenizer);
            } catch (const std::exception & e) { std::cerr << "tqserve: chat template: " << e.what() << "\n"; return 2; }
            if (!template_kwargs_text.empty()) {
                try { default_kwargs = tqllm::parse_json(template_kwargs_text); } catch (const std::exception & e) { std::cerr << "tqserve: --chat-template-kwargs: " << e.what() << "\n"; return 2; }
            }
            std::cerr << "tqserve: chat template: Jinja (" << src.size() << " bytes), llama.cpp's engine\n";
            if (tqserve::template_uses_current_date(src) && !(default_kwargs.kind == tqllm::Json::Object && default_kwargs.get("current_date"))) {
                std::cerr << "tqserve: chat template: puts today's date into the prompt, so the same question can get another answer on another day; "
                             "fix the date with --chat-template-kwargs '{\"current_date\":\"YYYY-MM-DD\"}'\n";
            }
            template_src = std::move(src);
            has_template = true;
            template_te = tqserve::detect_template_effort(template_src);
            if (!reasoning_set && tqserve::thinks_at_start(template_src, template_te.has_effort, effort_set, effort)) {
                reasoning = true;
                tqserve::serve_options().tools_effort_low =  // agent requests (tools) think briefly
                    tqserve::tools_effort_low_by_default(reasoning_set, effort_set);
                std::cerr << "tqserve: thinking on by " << (effort_set ? "--reasoning-effort" : "the template's default") << "; requests with tools: effort low unless they name one"
                             " (--reasoning on|off to set it for all)\n";
            }
        }
    }
    const auto startup_effort = tqserve::resolve_startup_effort(
        tqserve::serve_options(), template_te, template_src, has_template, effort, effort_set, reasoning, bool(renderer));
    effort = startup_effort.default_effort;
    tqserve::AheadWorker<tqllm::Model> ahead_worker{model, generation_mutex, running};
#if TQLLM_ENABLE_MONGRELKV
    tqllm::MongrelKvHostCache mk_host_cache;
    struct MkHostCacheScope {
        tqllm::MongrelKvHostCache * prev = nullptr;
        explicit MkHostCacheScope(tqllm::MongrelKvHostCache * c) {
            prev = tqserve::serve_options().mongrel_kv_cache;
            tqserve::serve_options().mongrel_kv_cache = c;
        }
        ~MkHostCacheScope() { tqserve::serve_options().mongrel_kv_cache = prev; }
    } mk_host_cache_scope(&mk_host_cache);
#endif

        if (monitor) {  // levels: the template's reasoning_effort, or the native Qwen layout where the server writes the effort text
            monitor->reasoning(reasoning, startup_effort.efforts, startup_effort.mon_effort);
        }
        std::cerr << "tqserve: engine turbo-tan/tqllm " TQLLM_COMMIT "\n";
        std::cerr << "tqserve: listening on " << host << ':' << port << " (model=" << name
                  << ", context=" << slot_context << (np > 1 ? " per slot, slots=" + std::to_string(np) : std::string())
                  << (idle_exit_seconds ? ", idle-exit=" + std::to_string(idle_exit_seconds) + "s" : std::string())
                  << ")\n";
        if (!scheduler) ahead_worker.look_for_work();

        IdleWatch idle{idle_exit_seconds};
        std::atomic<uint64_t> next_req_id{0};
        while (running.load(std::memory_order_relaxed)) {
            if (idle.expired(inflight.load())) {
                std::cerr << "tqserve: idle for " << idle.limit_s << " s with no request in flight; exiting cleanly\n";
                running.store(0, std::memory_order_relaxed);
                break;
            }
            {  // always poll with a short timeout so SIGINT/SIGTERM wakes the loop cleanly without closing `listener` early
                auto pf = tqnet::poll_entry(listener.fd, POLLIN);
                const int wait_ms = idle.poll_ms(inflight.load(), 200);
                const int pr = tqnet::poll(&pf, 1, wait_ms);
                if (pr == 0) continue;
                if (pr < 0) {
                    const int e = tqnet::last_error();
                    if (!running.load(std::memory_order_relaxed) || tqnet::interrupted(e)) break;
                    continue;
                }
                if (!running.load(std::memory_order_relaxed)) break;
            }
            const int client = tqnet::accept(listener.fd);
            if (client < 0) {
                const int e = tqnet::last_error();
                if (!running.load(std::memory_order_relaxed) || tqnet::interrupted(e)) break;
                std::cerr << "tqserve: accept failed (error " << e << ")\n";
                continue;
            }
            idle.touch();
            auto handle = [&, client](bool & stream_started) {
            tqnet::set_recv_timeout(client, 30);
            tqserve::Request request;
            std::string error;
            int status = 400;
            const bool received = receive_request(client, request, error, status);
            const std::string req_id = tqserve::resolve_request_id(
                received ? request.request_id : std::string(),
                next_req_id.fetch_add(1, std::memory_order_relaxed) + 1);
            if (!received) {
                send_all(client, response(status, tqserve::json_error(error), req_id));
                tqnet::close(client);
                return;
            }
            if (request.path == "/" || request.path == "/chat" || request.path == "/chat/" ||
                request.path == "/arena" || request.path == "/arena/" ||
                request.path == "/monitor" || request.path == "/monitor/" ||
                request.path == "/api/monitor/v1/snapshot" || request.path == "/api/monitor/v1/chat/completions") {
                if (!monitor_server->serve(client, request)) tqnet::close(client);
                return;
            }
            if (!tqserve::request_authorized(request, api_key)) {
                send_all(client, response(401, tqserve::json_error("invalid or missing API key"), req_id));
                tqnet::close(client);
                return;
            }

            // --np 1 (no scheduler): one generation at a time, but /health and /v1/models answer while it runs; every
            // connection has its own thread, so a long generation no longer blocks the accept loop
            static std::mutex single_slot;
            const bool mk_enabled = tqserve::serve_options().mongrel_kv.is_enabled();
            const bool status_path = (request.method == "GET" && (request.path == "/health" || (mk_enabled && request.path == "/props") || request.path == "/v1/models" || request.path == "/v1/models/" + name)) ||
                                     request.path == "/lora-adapters" ||
                                     (mk_enabled && (request.path == "/v1/mongrelkv/pages" || request.path.rfind("/v1/mongrelkv/pages/", 0) == 0)) ||
                                     (request.method == "POST" && request.path == "/v1/messages/count_tokens");  // never waits for the GPU
            const auto t_single_q0 = std::chrono::steady_clock::now();
            decltype(ahead_worker)::RequestGuard req_guard{ahead_worker, !scheduler && !status_path};
            std::unique_lock<std::mutex> hold(single_slot, std::defer_lock);
            if (!scheduler && !status_path) hold.lock();
            const auto t_single_q1 = std::chrono::steady_clock::now();
            if (!model.available()) {
                send_all(client, response(503, tqserve::json_error("layer split unavailable: lost a rank", "server_error"), req_id));
                tqnet::close(client);
                return;
            }
            std::string body;
            status = 200;
            if (request.method == "GET" && request.path == "/health") {
                std::string fit;  // what the memory fit chose (KV, context, buffers); quotes cannot occur in it
                for (char ch : model.fit_note()) if (ch != '"' && ch != '\\') fit += ch;
                const auto lt = model.load_timings();
                std::string lt_json;
                if (lt.total_load_ms > 0.0 || lt.populated) {
                    char lb[320];
                    std::snprintf(lb, sizeof lb, ",\"load_ms\":%.3f", lt.total_load_ms);
                    lt_json += lb;
                    if (lt.populated) {
                        std::snprintf(lb, sizeof lb,
                                      ",\"load_timings\":{\"total_ms\":%.3f,\"gguf_open_ms\":%.3f,\"file_read_ms\":%.3f,"
                                      "\"repack_ms\":%.3f,\"h2d_upload_ms\":%.3f,\"graph_setup_ms\":%.3f,\"host_tier_init_ms\":%.3f}",
                                      lt.total_load_ms, lt.gguf_open_ms, lt.file_read_ms,
                                      lt.repack_ms, lt.h2d_upload_ms, lt.graph_setup_ms, lt.host_tier_init_ms);
                        lt_json += lb;
                    }
                }
                body = "{\"status\":\"ok\",\"engine\":\"" TQLLM_COMMIT "\",\"context\":" + std::to_string(model.context()) +
                       ",\"fit\":\"" + fit + "\"" + (model.kernels().empty() ? std::string() : ",\"kernels\":\"" + model.kernels() + "\"") +
                       (plugins_json.empty() ? std::string() : ",\"plugins\":[" + plugins_json + "]") + lt_json + "}";
            } else if (mk_enabled && request.method == "GET" && request.path == "/props") {
                body = tqserve::mongrelkv_props_json(model, tqserve::serve_options().mongrel_kv);
#if TQLLM_ENABLE_MONGRELKV
            } else if (mk_enabled && request.method == "POST" && request.path == "/v1/mongrelkv/export") {
                try {
                    const auto & mk_cfg = tqserve::serve_options().mongrel_kv;
                    tqserve::MongrelKvExportSpec spec;
                    auto render_msgs = [&](const tqllm::Json & msgs_j, std::string & rerr) -> std::vector<uint32_t> {
                        if (msgs_j.kind != tqllm::Json::Array || msgs_j.arr.empty()) { rerr = "mongrel_kv_invalid: messages must be a non-empty array"; return {}; }
                        std::string fake = "{\"messages\":" + tqserve::dump(msgs_j) + ",\"enable_thinking\":false}";
                        auto pr = tqserve::parse_request(fake, 1, system, true, false, "off", renderer ? &renderer : nullptr, &default_kwargs);
                        if (!pr.ok) { rerr = pr.error; return {}; }
                        return tokenizer.encode(pr.prompt_text);
                    };
                    const std::string perr = tqserve::mongrelkv_parse_export_request(
                        std::string(request.body.begin(), request.body.end()), mk_cfg, request.tenant_id, tokenizer, render_msgs, spec);
                    if (!perr.empty()) {
                        status = 400; body = tqserve::json_error(perr);
                    } else {
                        std::vector<uint8_t> wire;
                        std::string eerr;
                        bool ran = true;
                        if (scheduler) {
                            ran = scheduler->try_on_engine_idle([&](tqllm::Model & m) {
                                eerr = m.export_mongrel_kv(0, spec.tokens, spec.opts, wire);
                            });
                        } else {
                            eerr = model.export_mongrel_kv(0, spec.tokens, spec.opts, wire);
                            tqserve::single_slot_active_salt().clear();
                        }
                        if (!ran) {
                            status = 409;
                            body = tqserve::json_error("mongrel_kv_busy: cannot export while requests are active", "conflict");
                        } else if (!eerr.empty()) {
                            status = 400; body = tqserve::json_error(eerr);
                        } else if (!spec.output_path.empty()) {
                            const size_t disk_cap = spec.opts.limits ? spec.opts.limits->disk_bytes : 0u;
                            const auto disk_src = spec.opts.limits ? spec.opts.limits->disk_source
                                                                   : tqllm::MongrelKvLimitSource::Default;
                            const std::string werr = tqserve::mongrelkv_write_confined_page(
                                mk_cfg.allowed_page_dirs.front(), spec.output_path, wire, &mk_host_cache, disk_cap, disk_src);
                            if (!werr.empty()) { status = 400; body = tqserve::json_error(werr); }
                            else {
                                const std::string sha = tqllm::mongrelkv_sha256_hex(wire.data(), wire.size());
                                char crc_buf[16];
                                std::snprintf(crc_buf, sizeof crc_buf, "%08x", tqllm::mongrelkv_crc32(wire.data(), wire.size()));
                                const auto caps = model.mongrel_kv_capabilities();
                                body = "{\"format\":"; tqserve::jstr(body, caps.format);
                                body += ",\"page_path\":"; tqserve::jstr(body, spec.output_path);
                                body += ",\"n_tokens\":" + std::to_string(spec.tokens.size()) + ",\"quant\":\"" + spec.quant_name +
                                        "\",\"scope\":\"" + spec.scope_name + "\",\"sha256\":\"" + sha +
                                        "\",\"crc32\":\"" + crc_buf + "\",\"bytes\":" + std::to_string(wire.size()) + "}";
                            }
                        } else {
                            const auto caps = model.mongrel_kv_capabilities();
                            tqserve::MongrelKvPageStore::Entry entry;
                            const std::string rerr = tqserve::mongrelkv_page_store().register_page(
                                mk_cfg, caps.supported ? caps.format : std::string{}, spec.tenant_id, spec.handle,
                                std::move(wire), entry, &mk_host_cache);
                            if (!rerr.empty()) { status = 400; body = tqserve::json_error(rerr); }
                            else {
                                char crc_buf[16];
                                std::snprintf(crc_buf, sizeof crc_buf, "%08x", entry.crc32);
                                body = "{\"format\":"; tqserve::jstr(body, entry.format);
                                body += ",\"handle\":"; tqserve::jstr(body, entry.handle);
                                body += ",\"n_tokens\":" + std::to_string(spec.tokens.size()) + ",\"quant\":\"" + spec.quant_name +
                                        "\",\"scope\":\"" + spec.scope_name + "\",\"sha256\":\"" + entry.sha256 +
                                        "\",\"crc32\":\"" + crc_buf + "\",\"bytes\":" + std::to_string(entry.wire_bytes.size()) + "}";
                            }
                        }
                    }
                } catch (const std::exception & e) {
                    status = 400; body = tqserve::json_error(e.what());
                }
            } else if (mk_enabled && request.method == "POST" && request.path == "/v1/mongrelkv/pages") {
                if (!tqserve::serve_options().mongrel_kv.allow_inline_pages) {
                    status = 400; body = tqserve::json_error("mongrel_kv_disabled: /v1/mongrelkv/pages requires --allow-mongrel-kv-inline");
                } else try {
                    const auto root = tqllm::parse_json(std::string(request.body.begin(), request.body.end()));
                    if (root.kind != tqllm::Json::Object) {
                        status = 400; body = tqserve::json_error("request body must be a JSON object");
                    } else {
                        const auto * b64 = root.get("page_b64");
                        if (!b64 || b64->kind == tqllm::Json::Null) b64 = root.get("page_base64");
                        const auto * h_fld = root.get("handle");
                        const auto * t_fld = root.get("tenant_id");
                        std::string req_handle, req_tenant;
                        if (!b64 || b64->kind != tqllm::Json::String || b64->str.empty()) {
                            status = 400; body = tqserve::json_error("page_b64 is required");
                        } else if (h_fld && h_fld->kind != tqllm::Json::Null && h_fld->kind != tqllm::Json::String) {
                            status = 400; body = tqserve::json_error("handle must be a string");
                        } else if (t_fld && t_fld->kind != tqllm::Json::Null && t_fld->kind != tqllm::Json::String) {
                            status = 400; body = tqserve::json_error("tenant_id must be a string");
                        } else {
                            if (h_fld && h_fld->kind == tqllm::Json::String) req_handle = h_fld->str;
                            if (t_fld && t_fld->kind == tqllm::Json::String) req_tenant = t_fld->str;
                            if (!request.tenant_id.empty() && !req_tenant.empty() && request.tenant_id != req_tenant) {
                                status = 400; body = tqserve::json_error("X-Tenant-Id header conflicts with tenant_id");
                            } else {
                                if (!request.tenant_id.empty()) req_tenant = request.tenant_id;
                                const auto & mk_cfg = tqserve::serve_options().mongrel_kv;
                                tqllm::MongrelKvResolvedLimits limits{};
                                std::vector<uint8_t> raw_page;
                                const auto lerr = tqllm::mongrelkv_resolve_effective_limits(mk_cfg, limits);
                                const auto derr = lerr.ok()
                                    ? tqllm::mongrelkv_base64_decode_bounded(b64->str, limits.inline_bytes, raw_page, limits.inline_source)
                                    : lerr;
                                if (!derr.ok()) {
                                    status = 400; body = tqserve::json_error(derr.code + ": " + derr.message);
                                } else {
                                    const auto caps = model.mongrel_kv_capabilities();
                                    tqserve::MongrelKvPageStore::Entry entry;
                                    const std::string rerr = tqserve::mongrelkv_page_store().register_page(
                                        mk_cfg, caps.supported ? caps.format : std::string{}, req_tenant, req_handle,
                                        std::move(raw_page), entry, &mk_host_cache);
                                    if (!rerr.empty()) {
                                        status = 400; body = tqserve::json_error(rerr);
                                    } else {
                                        char crc_buf[16];
                                        std::snprintf(crc_buf, sizeof crc_buf, "%08x", entry.crc32);
                                        body = "{\"handle\":"; tqserve::jstr(body, entry.handle);
                                        body += ",\"format\":"; tqserve::jstr(body, entry.format);
                                        body += ",\"sha256\":"; tqserve::jstr(body, entry.sha256);
                                        body += ",\"crc32\":\""; body += crc_buf; body += "\"";
                                        body += ",\"bytes\":" + std::to_string(entry.wire_bytes.size()) + "}";
                                    }
                                }
                            }
                        }
                    }
                } catch (const std::exception & e) {
                    status = 400; body = tqserve::json_error(e.what());
                }
            } else if (mk_enabled && request.method == "DELETE" && request.path.rfind("/v1/mongrelkv/pages/", 0) == 0) {
                const std::string handle = request.path.substr(sizeof("/v1/mongrelkv/pages/") - 1u);
                if (!tqserve::serve_options().mongrel_kv.allow_inline_pages) {
                    status = 400; body = tqserve::json_error("mongrel_kv_disabled: /v1/mongrelkv/pages requires --allow-mongrel-kv-inline");
                } else if (!tqserve::mongrelkv_page_store().remove(request.tenant_id, handle, &mk_host_cache)) {
                    status = 404; body = tqserve::json_error("page handle not found");
                } else {
                    body = "{\"deleted\":true,\"handle\":"; tqserve::jstr(body, handle); body += "}";
                }
#endif
            } else if (request.path == "/admin/slots" && (request.method == "GET" || request.method == "POST")) {
                // live parallelism: POST {"slots": k} admits at most k requests at once (1 .. --np), no reload
                if (!scheduler) {
                    status = 400;
                    body = tqserve::json_error("start tqserve with --np N (N > 1) to change slots live");
                } else {
                    if (request.method == "POST") {
                        const auto root = tqllm::parse_json(std::string(request.body.begin(), request.body.end()));
                        const auto * k = root.kind == tqllm::Json::Object ? root.get("slots") : nullptr;
                        if (!k || k->kind != tqllm::Json::Number || !(k->num >= 1 && k->num <= 2147483647.0)) {
                            status = 400;
                            body = tqserve::json_error("body must be {\"slots\": N}, N >= 1");
                        } else {
                            scheduler->set_limit(int(k->num));
                        }
                    }
                    if (status == 200) body = scheduler->status_json();
                }
            } else if (request.method == "POST" && request.path == "/admin/route") {
                // a front door's status query (tqserve --peer): the body is the rendered prompt
                if (!scheduler) {
                    status = 400;
                    body = tqserve::json_error("routing needs --np N (N > 1)");
                } else {
                    auto b = scheduler->route_status(std::string(request.body.begin(), request.body.end()));
                    b.state = state_addr;
                    body = tqserve::status_json(b);
                }
            } else if (request.method == "GET" && (request.path == "/v1/models" || request.path == "/v1/models/" + name)) {
                body = "{\"object\":\"list\",\"data\":[{\"id\":";
                tqserve::jstr(body, name);
                body += ",\"object\":\"model\",\"owned_by\":\"tqllm\"}]}";
            } else if (request.path == "/lora-adapters" && (request.method == "GET" || request.method == "POST")) {
                // llama.cpp's endpoint: GET lists [{"id", "path", "scale"}]; POST [{"id": N, "scale": S}] sets the scales of
                // requests without a "lora" field (adapters not listed keep theirs)
                auto & ld = tqserve::lora_defaults();
                std::lock_guard<std::mutex> lk(ld.mu);
                if (request.method == "POST") {
                    std::string err;
                    std::vector<float> sc = ld.scales;
                    try {
                        const auto root = tqllm::parse_json(std::string(request.body.begin(), request.body.end()));
                        if (tqserve::read_lora_list(root, sc, err)) ld.scales = sc;
                    } catch (const std::exception & e) { err = e.what(); }
                    if (!err.empty()) status = 400, body = tqserve::json_error(err);
                }
                if (status == 200) {
                    body = "[";
                    for (size_t i = 0; i < ld.paths.size(); ++i) {
                        body += std::string(i ? "," : "") + "{\"id\":" + std::to_string(i) + ",\"path\":";
                        tqserve::jstr(body, ld.paths[i]);
                        char num[32];
                        std::snprintf(num, sizeof num, "%g", double(ld.scales[i]));
                        body += std::string(",\"scale\":") + num + "}";
                    }
                    body += "]";
                }
#if TQLLM_WITH_CUDA
            } else if (request.method == "POST" && request.path == "/v1/embeddings" && !embedders.empty()) {
                // a tqSense embedding mode: "mode" picks one (default: the only one); the forward runs on the engine's thread
                // (np > 1) or under the generation lock (np 1), never beside a chat step
                const std::string text(request.body.begin(), request.body.end());
                std::string mode = embedders.begin()->first, err;
                try {
                    const auto root = tqllm::parse_json(text);
                    if (const auto * m = root.kind == tqllm::Json::Object ? root.get("mode") : nullptr; m && m->kind != tqllm::Json::Null) {
                        if (m->kind != tqllm::Json::String || !embedders.count(m->str)) err = "\"mode\" must name an embedding mode of this model";
                        else mode = m->str;
                    } else if (embedders.size() > 1) err = "this model has several embedding modes: name one with \"mode\"";
                } catch (const std::exception & e) { err = e.what(); }
                if (!err.empty()) {
                    status = 400; body = tqserve::json_error(err);
                } else {
                    auto & em = *embedders.at(mode);
                    std::tie(status, body) = embed_request(em, tokenizer, text, name, [&](const std::function<void()> & fwd) {
                        if (scheduler) scheduler->on_engine([&](tqllm::Model &) { fwd(); return 0; });
                        else { std::lock_guard<std::mutex> g(generation_mutex); fwd(); }
                    });
                }
#endif
            } else if (request.method == "POST" && request.path == "/v1/messages/count_tokens") {
                body = "{\"input_tokens\":" + std::to_string(request.body.size() / 4) + "}";  // estimate (Claude Code asks)
            } else if (request.method == "POST" && tqserve::api_for_path(request.path) != tqserve::Api::None) {
                // /v1/responses and /v1/messages are rewritten into a chat-completions request and their answers back
                const auto api = tqserve::api_for_path(request.path);
                const bool chat = api != tqserve::Api::Completions;
                std::string in(request.body.begin(), request.body.end()), adapt_error;
                if (api == tqserve::Api::Responses) in = tqserve::responses_to_chat(in, adapt_error);
                else if (api == tqserve::Api::Messages) in = tqserve::messages_to_chat(in, adapt_error);
                const auto t_gen_q0 = std::chrono::steady_clock::now();
                std::unique_lock<std::mutex> generation_lock(generation_mutex, std::defer_lock);
                if (!scheduler) generation_lock.lock();
                if (!scheduler) ahead_worker.cancel();
                double single_queue_ms = !scheduler
                    ? std::max(0.0,
                               std::chrono::duration<double, std::milli>(t_single_q1 - t_single_q0).count() +
                                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen_q0).count())
                    : 0.0;
                auto stamp_single_timings = [&](tqserve::DecodeResult & res) {
                    if (!scheduler && res.error.empty()) {
                        res.queue_ms = single_queue_ms;
                        single_queue_ms = 0.0;
                        res.load_ms = 0.0;
                    }
                };
                auto parsed = adapt_error.empty()
                    ? tqserve::parse_request(in, max_tokens, system, chat, reasoning, effort, renderer ? &renderer : nullptr, &default_kwargs, request.tenant_id)
                    : tqserve::ChatRequest{};
                if (parsed.ok && parsed.asked_max_tokens)
                    std::fprintf(stderr, "tqserve: request max_tokens %u capped at --max-tokens %u\n", parsed.asked_max_tokens, parsed.max_tokens);
                std::atomic<int> * local_routed = nullptr;  // the router's count for this box, released when the request ends
                struct RoutedDone { std::atomic<int> *& n; ~RoutedDone() { if (n) --*n; } } routed_done{local_routed};
                if (parsed.ok && adapt_error.empty() && scheduler && !peers.empty() && !request.routed && !parsed.mongrel_kv.has_value()) {
                    // multi-box: query every box at once, pick the one expected to answer first (serve/router.hpp)
                    std::vector<tqserve::BoxStatus> boxes(peers.size() + 1);
                    std::vector<std::thread> asks;
                    const std::string peer_auth = !request.authorization.empty()
                        ? request.authorization
                        : (!request.api_key.empty() ? "Bearer " + request.api_key : std::string());
                    for (size_t i = 0; i < peers.size(); ++i)
                        asks.emplace_back([&, i] { boxes[i + 1] = tqserve::peer_status(peers[i], parsed.prompt_text, peer_auth, 100); });
                    boxes[0] = scheduler->route_status(parsed.prompt_text);
                    boxes[0].state = state_addr;
                    boxes[0].helped = engine.split_experts && engine.tp_rank == 0;
                    for (auto & t : asks) t.join();
                    const double prompt = double(parsed.prompt_text.size()) / scheduler->chars_per_token();
                    const double gen = std::min<double>(parsed.max_tokens, 512);
                    static std::vector<std::atomic<int>> inflight(peers.size() + 1);  // routed here, not finished
                    static std::vector<tqserve::PeerMemory> memory(peers.size() + 1);  // last answer per peer (router.hpp)
                    static std::mutex route_mutex;
                    int pick = 0; tqserve::RoutePick rp;
                    uint64_t route_id = 0;
                    std::vector<bool> answered;
                    for (const auto & box : boxes) answered.push_back(box.ok);
                    {
                        std::lock_guard<std::mutex> lk(route_mutex);
                        for (size_t i = 0; i < boxes.size(); ++i) {
                            boxes[i].inflight = inflight[i].load();
                            if (i > 0) boxes[i] = tqserve::remembered_status(boxes[i], memory[i]);
                        }
                        // the last known holder of this conversation survives a late status answer (router.hpp HolderMemory)
                        static tqserve::HolderMemory holders;
                        const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
                        const size_t hkey = tqserve::HolderMemory::key(parsed.prompt_text);
                        holders.note(boxes, hkey, now_s);
                        holders.apply(boxes, hkey, now_s);
                        for (size_t i = 1; i < boxes.size(); ++i) {
                            tqserve::Peer at;
                            boxes[i].front_fetches = tqserve::parse_peer(boxes[i].state, at) && tqserve::is_state_peer(state_peers, at);
                        }
                        rp = tqserve::pick_box_fetch(boxes, prompt, gen, link_rate.get());
                        pick = rp.box;
                        if (monitor) route_id = monitor->route(boxes, answered, rp, link_rate.measured());
                        holders.served(hkey, pick, prompt, now_s);
                        if (tqllm::debug_on("route"))
                            std::fprintf(stderr, "tqserve: route key %zx -> box %d (reuse b0 %.0f b1 %.0f, fetch from %d)\n", hkey & 0xffffff, pick,
                                         boxes[0].reuse, boxes.size() > 1 ? boxes[1].reuse : 0.0, rp.owner);
                        ++inflight[size_t(pick)];
                        if (tqllm::debug_on("route")) {
                            std::string line = "tqserve: route -> box " + std::to_string(pick) + " |";
                            for (size_t i = 0; i < boxes.size(); ++i) {
                                const auto & b = boxes[i];
                                char buf[160];
                                std::snprintf(buf, sizeof buf, " b%zu ok %d free %d busy %d queued %d inflight %d reuse %.0f cost %.2f", i, int(b.ok),
                                              b.free, b.busy, b.queued, b.inflight, b.reuse, b.ok ? tqserve::route_cost(b, prompt, gen) : -1.0);
                                line += buf;
                            }
                            std::fprintf(stderr, "%s\n", line.c_str());
                        }
                    }
                    // the state to fetch (router-set only): "owner state address;positions=N"
                    const std::string owner_hint = rp.owner >= 0 ? boxes[size_t(rp.owner)].state + ";positions=" + std::to_string(int64_t(boxes[size_t(rp.owner)].reuse)) : std::string();
                    if (rp.owner >= 0 && tqllm::debug_on("route")) std::fprintf(stderr, "tqserve: route -> box %d fetching from box %d (%s, %.0f ms priced)\n", pick, rp.owner, owner_hint.c_str(), rp.fetch_s * 1e3);
                    if (pick == 0 && rp.owner > 0) {  // served here, from a peer's state
                        tqserve::Peer o; double held = 0;
                        if (tqserve::parse_state_owner(owner_hint, o, held)) fetch_if_cheaper(parsed, o, held);
                    }
                    if (pick > 0) {
                        const auto & peer = peers[size_t(pick - 1)];
                        const bool sent = tqserve::peer_proxy(peer, tqserve::forward_bytes(request, peer, owner_hint), client);
                        --inflight[size_t(pick)];
                        if (monitor) monitor->route_forwarded(route_id, sent);
                        if (sent) { tqnet::close(client); return; }
                        std::fprintf(stderr, "tqserve: peer %s:%u did not take the request; serving it here\n", peer.host.c_str(), unsigned(peer.port));
                        ++inflight[0];
                    }
                    local_routed = &inflight[0];
                } else if (parsed.ok && adapt_error.empty() && scheduler && request.routed && !request.state_owner.empty()) {
                    // routed here with a state to fetch
                    tqserve::Peer o; double held = 0;
                    if (tqserve::parse_state_owner(request.state_owner, o, held)) fetch_if_cheaper(parsed, o, held);
                }
                if (monitor && parsed.ok) parsed.observation = monitor->begin();
                if (!adapt_error.empty()) { parsed.ok = false; parsed.error = adapt_error; }
                if (parsed.ok && tqserve::chat_budget_eligible(parsed))
                    tqserve::resolve_thinking_budget(
                        parsed, thinking_budget,
                        tqserve::muse_effective_budget_message(tqserve::serve_options(), parsed, budget_message_set, budget_message),
                        answer_reserve);
                // --prompt-cache on (or not given: an engine may keep the cache by default, Flash-Next does), after a chat reply: the
                // engine may prefill the reply as the client will return it while the server is idle (Engine::prefill_ahead; an
                // engine that keeps no cache returns at once). Not for tool calls (the next request follows at once) or image prompts.
                auto prefill_ahead = [&](const tqserve::DecodeResult & reply) {
                    if ((!engine.prompt_cache && engine.prompt_cache_set) || scheduler || !chat || !reply.error.empty() ||
                        reply.finish_reason == "cancelled" || !reply.tool_calls.empty() || !parsed.images.empty() ||
                        parsed.mongrel_kv.has_value()) return false;
                    // rendered on the worker: a non-streamed reply is sent without waiting for it
                    ahead_worker.post([&tokenizer, &renderer, &default_kwargs, body = in, reply, max_tokens, system, reasoning, effort] {
                        const auto prefix = tqserve::next_prompt_prefix_parts(body, reply, tqserve::returns_reasoning(body), max_tokens, system, reasoning,
                                                                              effort, renderer ? &renderer : nullptr, &default_kwargs);
                        return prefix.text.empty()
                                   ? std::vector<uint32_t>{}
                                   : tqserve::encode_prompt_cached(tokenizer, prefix.text,
                                                                   prefix.literal_ranges.empty() ? nullptr : &prefix.literal_ranges);
                    });
                    return true;
                };
                std::optional<tqserve::DecodeResult> post_reply;
                if (!parsed.ok) {
                    status = 400;
                    body = tqserve::json_error(parsed.error);
                } else if (parsed.stream) {
                    stream_started = true;
                    send_all(client, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                     "X-Request-Id: " + req_id + "\r\nConnection: close\r\n\r\n");
                    // a heartbeat whenever the answer is quiet for 5 s (prefill, a tool call held back): a real event of
                    // the stream's API, so agent clients with an event-idle watchdog keep the stream (stream_heartbeat.hpp)
                    std::unique_ptr<tqserve::ResponsesSse> rsse;
                    std::unique_ptr<tqserve::MessagesSse> msse;
                    auto raw = [&](const std::string & d) { return send_all(client, d); };
                    if (api == tqserve::Api::Responses) { rsse = std::make_unique<tqserve::ResponsesSse>(name, raw); rsse->begin(); }
                    if (api == tqserve::Api::Messages) { msse = std::make_unique<tqserve::MessagesSse>(name, raw); msse->begin(); }
                    auto client_gone = std::make_shared<std::atomic<bool>>(false);
                    tqserve::StreamHeartbeat heartbeat(std::chrono::seconds(5), [&, client_gone] {
                        const bool ok = rsse ? rsse->heartbeat() : msse ? msse->heartbeat() : raw(": keepalive\n\n");
                        if (!ok) client_gone->store(true, std::memory_order_relaxed);
                        return ok;
                    });
                    parsed.is_cancelled = [client_gone, client] {
                        return !running.load(std::memory_order_relaxed) || client_gone->load(std::memory_order_relaxed) || tqnet::peer_closed(client);
                    };
                    auto send = [&](const std::string & d) {
                        std::lock_guard<std::mutex> lk(heartbeat.lock());
                        const bool ok = rsse ? rsse->feed(d) : msse ? msse->feed(d) : raw(d);
                        heartbeat.wrote();
                        return ok;
                    };
                    auto run_stream = [&](const tqserve::ChatRequest & r, tqserve::StreamWriter & w) {
                        auto on_tokens = [&](const std::vector<uint32_t> & ids) { return w.update(ids); };
                        bool slot_started = false;
                        auto result = guarded([&] {
                            return scheduler ? scheduler->submit_stream(r, on_tokens)
                                             : tqserve::decode_stream(tokenizer, model, r, slot_context, on_tokens, slot_started);
                        }, [&] { if (slot_started) model.spec_abort(0); }, !scheduler);
                        stamp_single_timings(result);
                        observe_result(r.observation, result);
                        return result;
                    };
                    if (tqserve::chat_budget_eligible(parsed) && parsed.thinking_budget > 0 && static_cast<uint32_t>(parsed.thinking_budget) < parsed.max_tokens) {
                        tqserve::Scheduler::BudgetScope budget_guard(scheduler.get(), parsed);
                        const bool muse_ch = tqserve::serve_options().muse_channels;
                        const auto base_ids = parsed.prompt_ids.empty()
                            ? tqserve::encode_prompt_cached(tokenizer, parsed.prompt_text,
                                                            parsed.literal_ranges.empty() ? nullptr : &parsed.literal_ranges)
                            : parsed.prompt_ids;
                        auto phase1 = tqserve::make_budget_phase1(parsed, base_ids, muse_ch);
                        tqserve::StreamWriter w(tokenizer, parsed, name, send);
                        auto first = run_stream(phase1, w);
                        if (!first.error.empty()) w.error(first.error);
                        else if (first.finish_reason == "cancelled") std::fprintf(stderr, "tqserve: request cancelled (client disconnected)\n");
                        else if (first.finish_reason != "length" ||
                                 (muse_ch && (!first.think_opened || first.think_closed ||
                                              first.completion_tokens >= parsed.max_tokens))) {
                            w.close(first);
                            if (muse_ch && !prefill_ahead(first) && !scheduler) ahead_worker.post_drain();
                        } else {
                            std::vector<uint32_t> forced;
                            if (first.think_opened && !first.think_closed) {
                                const auto & so = tqserve::serve_options();
                                forced = tqserve::encode_budget_force_close(
                                    tokenizer,
                                    tqserve::muse_effective_budget_message(so, parsed, budget_message_set),
                                    tqserve::muse_effective_think_close(so, parsed));
                            }
                            auto phase2 = tqserve::make_budget_phase2(parsed, base_ids, first.raw_token_ids, forced, first.completion_tokens);
                            const bool can_phase2 = phase2.max_tokens > 0 &&
                                                    tqserve::budget_phase2_fits(base_ids.size(), first.raw_token_ids.size(),
                                                                                forced.size(), slot_context);
                            if (!can_phase2) {
                                tqserve::DecodeResult empty_more;
                                empty_more.finish_reason = "length";
                                empty_more.queue_ms = 0.0;
                                empty_more.load_ms = 0.0;
                                w.close(tqserve::combine_budget_phases(
                                    tokenizer, parsed, first, empty_more, {},
                                    [](const auto & tk, const auto & rq, const auto & ids, auto & res) {
                                        tqserve::finish(tk, rq, ids, res);
                                    }));
                            } else if (!w.update(first.raw_token_ids) || !w.append(forced.data(), forced.size())) {
                                if (parsed.observation) parsed.observation->finish("cancelled");
                                std::fprintf(stderr, "tqserve: request cancelled (client disconnected)\n");
                            } else {
                                size_t p2_seen = 0;
                                auto on_phase2 = [&](const std::vector<uint32_t> & ids) {
                                    const size_t from = std::min(p2_seen, ids.size());
                                    p2_seen = std::max(p2_seen, ids.size());
                                    return w.append(ids.data() + from, ids.size() - from);
                                };
                                bool slot_started = false;
                                auto more = guarded([&] {
                                    return scheduler ? scheduler->submit_stream(phase2, on_phase2)
                                                     : tqserve::decode_stream(tokenizer, model, phase2, slot_context, on_phase2, slot_started);
                                }, [&] { if (slot_started) model.spec_abort(0); }, !scheduler);
                                stamp_single_timings(more);
                                observe_result(phase2.observation, more);
                                if (!more.error.empty()) w.error(more.error);
                                else if (more.finish_reason == "cancelled") std::fprintf(stderr, "tqserve: request cancelled (client disconnected)\n");
                                else {
                                    w.close(tqserve::combine_budget_phases(
                                        tokenizer, parsed, first, more, forced,
                                        [](const auto & tk, const auto & rq, const auto & ids, auto & res) {
                                            tqserve::finish(tk, rq, ids, res);
                                        }));
                                }
                            }
                        }
                    } else {
                        tqserve::StreamWriter out(tokenizer, parsed, name, send);
                        const auto generated = run_stream(parsed, out);
                        if (!generated.error.empty()) out.error(generated.error);
                        else if (generated.finish_reason == "cancelled") std::fprintf(stderr, "tqserve: request cancelled (client disconnected)\n");
                        else out.close(generated);
                        if (!prefill_ahead(generated) && !scheduler && generated.error.empty()) ahead_worker.post_drain();
                    }
                    if (!scheduler && model.available() && !tqserve::context_lost()) model.set_continuation(0);  // release a thinking budget's held phase 1 state
                    if (parsed.observation) parsed.observation->finish();
                    heartbeat.stop();  // before the socket closes (its number may be reused at once)
                    tqnet::close(client);
                    return;
                } else {
                    parsed.is_cancelled = [client] { return !running.load(std::memory_order_relaxed) || tqnet::peer_closed(client); };
                    auto run = [&](const tqserve::ChatRequest & r) {
                        bool slot_started = false;
                        auto result = guarded([&] {
                            // a client that hung up (pi cancelled, a peer's proxy closed) cancels its request, as a stream's does
                            auto alive = [client] {
                                if (!running.load(std::memory_order_relaxed)) return false;
                                tqnet::pollfd_t pf[1] = {tqnet::poll_entry(client, POLLRDHUP)};
                                return tqnet::poll(pf, 1, 0) <= 0 || !(pf[0].revents & (POLLRDHUP | POLLHUP | POLLERR));
                            };
                            return scheduler ? scheduler->submit(r, alive) : tqserve::decode(tokenizer, model, r, slot_context, slot_started);
                        }, [&] { if (slot_started) model.spec_abort(0); }, !scheduler);
                        stamp_single_timings(result);
                        observe_result(r.observation, result);
                        return result;
                    };
                    tqserve::DecodeResult generated;
                    std::vector<tqserve::DecodeResult> batch;  // a list of prompts: one result each, back to back
                    if (!parsed.batch_prompts.empty()) {
                        for (size_t k = 0; k < parsed.batch_prompts.size() && generated.error.empty(); ++k) {
                            auto one = parsed;
                            one.batch_prompts.clear(), one.batch_readouts.clear();
                            one.prompt_ids = parsed.batch_prompts[k];
                            one.readouts = parsed.batch_readouts[k];
                            batch.push_back(run(one));
                            if (!batch.back().error.empty() || batch.back().finish_reason == "cancelled") {
                                generated = batch.back();
                                break;
                            }
                        }
                    } else if (tqserve::chat_budget_eligible(parsed) && parsed.thinking_budget > 0 && static_cast<uint32_t>(parsed.thinking_budget) < parsed.max_tokens) {
                        tqserve::Scheduler::BudgetScope budget_guard(scheduler.get(), parsed);
                        // thinking budget (Qwen's method): think for at most N tokens; if still open at the budget cap,
                        // append forced-close token IDs (no re-tokenization of Phase 1 text) and continue in Phase 2.
                        const bool muse_ch = tqserve::serve_options().muse_channels;
                        const auto base_ids = parsed.prompt_ids.empty()
                            ? tqserve::encode_prompt_cached(tokenizer, parsed.prompt_text,
                                                            parsed.literal_ranges.empty() ? nullptr : &parsed.literal_ranges)
                            : parsed.prompt_ids;
                        auto phase1 = tqserve::make_budget_phase1(parsed, base_ids, muse_ch);
                        generated = run(phase1);
                        const bool run_phase2 = generated.error.empty() && generated.finish_reason == "length" &&
                                                (!muse_ch || (generated.think_opened && !generated.think_closed &&
                                                              generated.completion_tokens < parsed.max_tokens));
                        if (run_phase2) {
                            std::vector<uint32_t> forced;
                            if (generated.think_opened && !generated.think_closed) {
                                const auto & so = tqserve::serve_options();
                                forced = tqserve::encode_budget_force_close(
                                    tokenizer,
                                    tqserve::muse_effective_budget_message(so, parsed, budget_message_set),
                                    tqserve::muse_effective_think_close(so, parsed));
                            }
                            auto phase2 = tqserve::make_budget_phase2(parsed, base_ids, generated.raw_token_ids, forced, generated.completion_tokens);
                            const bool can_phase2 = phase2.max_tokens > 0 &&
                                                    tqserve::budget_phase2_fits(base_ids.size(), generated.raw_token_ids.size(),
                                                                                forced.size(), slot_context);
                            tqserve::DecodeResult more;
                            if (can_phase2) more = run(phase2);
                            else {
                                forced.clear();
                                more.finish_reason = "length";
                                more.queue_ms = 0.0;
                                more.load_ms = 0.0;
                            }
                            if (!more.error.empty()) generated.error = more.error;
                            else if (more.finish_reason == "cancelled") generated.finish_reason = "cancelled";
                            else {
                                generated = tqserve::combine_budget_phases(
                                    tokenizer, parsed, generated, more, forced,
                                    [](const auto & tk, const auto & rq, const auto & ids, auto & res) {
                                        tqserve::finish(tk, rq, ids, res);
                                    });
                                if (muse_ch) post_reply = generated;
                            }
                        } else if (muse_ch && generated.error.empty()) {
                            post_reply = generated;
                        }
                    } else {
                        generated = run(parsed);
                        if (generated.error.empty()) post_reply = generated;
                    }
                    if (!scheduler && model.available() && !tqserve::context_lost()) model.set_continuation(0);
                    if (generated.error.empty() && generated.finish_reason == "cancelled") {
                        if (parsed.observation) parsed.observation->finish("cancelled");
                        std::fprintf(stderr, "tqserve: request cancelled (client disconnected)\n");
                        tqnet::close(client);
                        return;
                    }
                    if (!generated.error.empty()) {
                        status = generated.error.rfind(kFailed, 0) == 0 ? 500 : 400;
                        body = tqserve::json_error(generated.error, status == 500 ? "server_error" : "invalid_request_error");
                    } else {
                        body = batch.empty() ? tqserve::completion_json(name, generated, chat) : tqserve::completion_json(name, batch, chat);
                        if (api == tqserve::Api::Responses) body = tqserve::chat_to_responses(body, name);
                        else if (api == tqserve::Api::Messages) body = tqserve::chat_to_messages(body, name);
                    }
                }
                if (parsed.observation) parsed.observation->finish(status == 200 ? "complete" : "failed");
                if (status != 200 && api == tqserve::Api::Messages) body = tqserve::messages_error(body);
                send_all(client, response(status, body, req_id));
                tqnet::close(client);
                if (status == 200 && parsed.ok && adapt_error.empty() && !scheduler && parsed.batch_prompts.empty()) {
                    // Post idle drain / prefill-ahead strictly after sending and closing the HTTP reply
                    if (!post_reply || !prefill_ahead(*post_reply))
                        ahead_worker.post_drain();
                }
                return;
            } else {
                const bool known_path = request.path == "/health" || (mk_enabled && request.path == "/props") || request.path == "/v1/models" || request.path == "/admin/slots" || request.path == "/admin/route" || request.path == "/lora-adapters" ||
                    (mk_enabled && (request.path == "/v1/mongrelkv/pages" || request.path == "/v1/mongrelkv/export" || request.path.rfind("/v1/mongrelkv/pages/", 0) == 0)) ||
                    request.path == "/v1/models/" + name || tqserve::api_for_path(request.path) != tqserve::Api::None;
                status = known_path ? 405 : 404;
                body = tqserve::json_error(known_path ? "method not allowed" : "not found");
            }
            send_all(client, response(status, body, req_id));
            tqnet::close(client);
            };
            if (scheduler || monitor) {
                const int max_conn = std::max(64, int(np) * 2 + 16);
                if (inflight >= max_conn) {
                    send_all(client,response(503,tqserve::json_error("too many connections"))); tqnet::close(client); continue;
                }
                ++inflight;
                try { std::thread([handle, &inflight, &idle, client] {
                    bool stream_started = false;
                    try { handle(stream_started); }
                    catch (const std::exception & e) {  // never a silent empty reply: log it and answer 500
                        std::fprintf(stderr, "tqserve: request failed: %s\n", e.what());
                        if (!stream_started) send_all(client, response(500, tqserve::json_error(std::string("request failed: ") + e.what())));
                        tqnet::close(client);
                    }
                    catch (...) {
                        std::fputs("tqserve: request failed (unknown exception)\n", stderr);
                        if (!stream_started) send_all(client, response(500, tqserve::json_error("request failed")));
                        tqnet::close(client);
                    }
                    idle.touch();
                    --inflight;
                }).detach(); }
                catch (...) { idle.touch(); --inflight; tqnet::close(client); }
            } else {
                bool stream_started = false;
                handle(stream_started);
                idle.touch();
            }
        }
        if (scheduler) scheduler->shutdown();  // fails queued and running requests so their connection threads can answer
        ahead_worker.cancel();
        for (; inflight > 0;) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        scheduler.reset();  // destroy only after every connection thread (and its PreparingGuard / submit) has exited
        ahead_worker.shutdown();
        server_lease.release();
        return 0;  // unwinds ahead_worker, default_kwargs, renderer, scheduler, embedders, model, vis before listener closes last
    } catch (const std::exception & e) {
        std::cerr << "tqserve: " << e.what() << "\n";
        return 1;
    }
}
