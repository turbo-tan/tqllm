#include "serve/monitor_server.hpp"
#include <atomic>
#include <condition_variable>
#include <iostream>
#include <stdexcept>
#include <fstream>
#include <thread>
#include <cmath>
#if defined(__linux__)
#include <filesystem>
#include <unistd.h>
#endif

using tqserve::Monitor;
void check(bool value, const char * message) { if (!value) throw std::runtime_error(message); }
tqllm::Json snapshot(Monitor & m) { return tqllm::parse_json(m.snapshot()); }
const tqllm::Json & latest(const tqllm::Json & j) { return j.get("requests")->arr.back(); }

#if defined(__linux__)
std::string get(uint16_t port, const std::string & path, const std::string & auth = {}, const std::string & method = "GET", const std::string & body = {},
                const std::string & origin = {}, const std::string & type = "application/json") {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    check(fd >= 0, "client socket");
    timeval timeout{3, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    sockaddr_in address{}; address.sin_family = AF_INET; address.sin_port = htons(port); address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    check(connect(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0, "client connect");
    const std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n" +
        (auth.empty() ? "" : "Authorization: Bearer " + auth + "\r\n") +
        (origin.empty() ? "" : "Origin: " + origin + "\r\n") +
        "Content-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    check(send(fd, request.data(), request.size(), MSG_NOSIGNAL) == ssize_t(request.size()), "client send");
    std::string result; char buffer[8192]; ssize_t n;
    while ((n = recv(fd, buffer, sizeof(buffer), 0)) > 0) result.append(buffer, size_t(n));
    close(fd); return result;
}
void chat_proxy_gate() {
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{}; address.sin_family = AF_INET; address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    check(bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0 && listen(listener, 1) == 0, "upstream bind");
    socklen_t size = sizeof(address); getsockname(listener, reinterpret_cast<sockaddr *>(&address), &size);
    const auto upstream_port = ntohs(address.sin_port);
    Monitor monitor({"fixture", "test", "localhost", "", 2048, 1});
    tqserve::MonitorServer server(monitor, "127.0.0.1", 0, "test-key", {}, upstream_port);
    std::mutex mutex; std::condition_variable wake; bool admitted = false, release = false, forwarded = false;
    const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"private prompt\"}],\"stream\":true}";
    std::thread upstream([&] {
        const int fd = accept(listener, nullptr, nullptr);
        tqserve::RequestReader reader(1024 * 1024); uint8_t data[4096];
        while (!reader.complete() && !reader.failed()) { const auto n = recv(fd, data, sizeof(data), 0); if (n <= 0) break; reader.append(data, size_t(n)); }
        const auto request = reader.request();
        { std::lock_guard<std::mutex> lock(mutex); forwarded = request.ok() && request.path == "/v1/chat/completions" && request.authorization == "Bearer test-key" && std::string(request.body.begin(), request.body.end()) == body; admitted = true; }
        wake.notify_all();
        { std::unique_lock<std::mutex> lock(mutex); wake.wait_for(lock, std::chrono::seconds(5), [&] { return release; }); }
        const std::string response = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: [DONE]\n\n";
        send(fd, response.data(), response.size(), MSG_NOSIGNAL); close(fd);
    });
    std::string streamed;
    std::thread chat([&] { streamed = get(server.port(), "/api/monitor/v1/chat/completions", "test-key", "POST", body); });
    { std::unique_lock<std::mutex> lock(mutex); check(wake.wait_for(lock, std::chrono::seconds(3), [&] { return admitted; }), "chat not forwarded"); }
    const auto start = std::chrono::steady_clock::now();
    const auto metrics = get(server.port(), "/api/monitor/v1/snapshot", "test-key");
    check(metrics.find("200 OK") != std::string::npos && std::chrono::steady_clock::now() - start < std::chrono::milliseconds(400), "chat blocks telemetry");
    check(metrics.find("\"cluster\":{") != std::string::npos, "cluster telemetry over HTTP");
    check(get(server.port(), "/api/monitor/v1/snapshot").find("401") != std::string::npos, "unauthenticated cluster telemetry");
    check(metrics.find("private prompt") == std::string::npos, "chat body leaked into telemetry");
    check(get(server.port(), "/api/monitor/v1/chat/completions", "test-key", "POST", body).find("429") != std::string::npos, "unbounded chat concurrency");
    check(get(server.port(), "/api/monitor/v1/chat/completions", "", "POST", body).find("401") != std::string::npos, "unauthenticated chat");
    check(get(server.port(), "/api/monitor/v1/chat/completions", "test-key", "POST", body, "https://other.invalid").find("403") != std::string::npos, "cross-origin chat");
    check(get(server.port(), "/api/monitor/v1/chat/completions", "test-key", "POST", body, "", "text/plain").find("403") != std::string::npos, "simple-request CSRF");
    { std::lock_guard<std::mutex> lock(mutex); release = true; } wake.notify_all();
    upstream.join(); chat.join(); close(listener);
    check(forwarded && streamed.find("hello") != std::string::npos && streamed.find("[DONE]") != std::string::npos, "SSE/body/auth proxy contract");
}

#endif

#if defined(__linux__)
struct FixtureController {
    Monitor & m;
    const std::vector<tqserve::BoxStatus> & boxes;
    std::shared_ptr<Monitor::Request> job;
    std::string last_mode;

    void apply(const std::string & mode, int step) {
        if (mode.empty()) return;
        if (mode != last_mode) {
            if (job) {
                if (last_mode == "decode") job->timings(8192, 128, 1000, 1200, 0, 0);
                job->finish();
            }
            if (mode == "cluster-shift") {
                auto shifted = boxes;
                shifted[1].ok = false;
                m.route_forwarded(m.route(shifted, {true, false, false}, {1}, 822e6), false);
            }
            if (mode != "idle" && mode != "empty" && mode != "cluster-shift") job = m.begin();
            if (mode == "prefill" || mode == "decode") job->prefill(8192);
            if (mode == "decode") { std::this_thread::sleep_for(std::chrono::seconds(1)); job->progress(8192, 8192); job->decoding(); }
            if (mode == "failed") job->finish("failed");
            if (mode == "cancelled") job->finish("cancelled");
            last_mode = mode;
        }
        if (mode == "prefill" && job) job->progress(uint32_t(std::min(8192, (step + 1) * 128)), 8192);
        if (mode == "decode" && job) job->tokens(uint32_t(step % 512 + 1));
    }
};

std::string read_fixture_mode(const std::string & path) {
    std::ifstream file(path);
    std::string mode;
    if (!(file >> mode)) return {};
    return mode;
}
#endif

int main(int argc, char ** argv) {
    try {
        Monitor m({"Sample Qwen engine", "fixture", "Test host", "", 32768, 2});
        m.reasoning(false, {"low", "medium", "xhigh"}, "medium");  // a template with reasoning_effort, thinking off by default
        m.cluster({"GB10 worker", "RTX worker"}, {
            {0, "0000:01:00.0", 0, 32, "GeForce RTX 3090", 19.2 * (1ull << 30), 24.0 * (1ull << 30), "Test host", 82.0, 58.0, 240.0},
            {1, "0000:0b:00.0", 32, 64, "GeForce RTX 3090", 17.1 * (1ull << 30), 24.0 * (1ull << 30), "Test host", 76.0, 64.0, 215.0},
        });
        const std::vector<tqserve::BoxStatus> boxes = {
            {true, 2, 2, 0, 0, 0, 1476, 91},
            {true, 1, 3, 1, 0, 16750, 2460, 106},
            {false},
        };
        m.route(boxes, {true, true, false}, {0, 1, 0.16}, 822e6);
        m.route_forwarded(m.route(boxes, {true, true, false}, {2}, 822e6), false);
        m.route_forwarded(m.route(boxes, {true, true, false}, {1}, 822e6), true);
        {
            const auto model = snapshot(m);
            const auto * cluster = model.get("cluster");
            check(cluster->get("nodes")->arr.size() == 3 && cluster->get("devices")->arr.size() == 2, "cluster topology");
            const auto & d0 = cluster->get("devices")->arr[0];
            const auto & d1 = cluster->get("devices")->arr[1];
            check(d0.get("host")->str == "Test host" && d0.get("gpu_percent")->num == 82.0 &&
                  d0.get("gpu_celsius")->num == 58.0 && d0.get("gpu_watts")->num == 240.0, "rank 0 metrics");
            check(d1.get("host")->str == "Test host" && d1.get("gpu_percent")->num == 76.0 &&
                  d1.get("gpu_celsius")->num == 64.0 && d1.get("gpu_watts")->num == 215.0, "rank 1 metrics");
            const auto & routes = cluster->get("routes")->arr;
            check(routes[0].get("outcome")->str == "forwarded" && routes[1].get("outcome")->str == "local fallback" &&
                  routes[2].get("state_source")->num == 1, "cluster routing outcomes");
            check(cluster->get("state_link_bytes_per_second")->num == 822e6, "measured state link");
        }
#if defined(__linux__)
        if (argc >= 3 && argc <= 5 && std::string(argv[1]) == "--fixture") {
            tqserve::MonitorServer server(m, "127.0.0.1", 0, argc >= 4 ? argv[3] : "", {}, argc == 5 ? uint16_t(std::stoul(argv[4])) : 0);
            std::cout << server.port() << std::endl;
            const std::string initial_mode = read_fixture_mode(argv[2]);
            for (int i = 0; i < (initial_mode == "empty" ? 0 : 6); ++i) {
                auto history = m.begin(); history->prefill(1024 * uint32_t(i + 1)); history->decoding();
                history->tokens(128); history->timings(1024 * uint32_t(i + 1), 128, 500 + i * 100, 1500, 140, 110);
                history->finish(i == 2 ? "cancelled" : "complete");
            }
            FixtureController fixture{m, boxes, {}, {}};
            for (int step = 0; step < 1200; ++step) {
                fixture.apply(read_fixture_mode(argv[2]), step);
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            return 0;
        }
#else
        (void)argc; (void)argv;
#endif
        auto j = snapshot(m);
        check(j.get("schema_version")->num == 1, "version");
        check(j.get("requests")->arr.empty(), "initial empty");
        check(j.get("hardware")->get("gpu_percent")->kind == tqllm::Json::Null, "unknown is null");
        {
            const auto * rs = j.get("engine")->get("reasoning");
            check(rs && rs->get("default_on")->kind == tqllm::Json::Bool && rs->get("default_on")->num == 0 && rs->get("efforts")->arr.size() == 3 &&
                  rs->get("efforts")->arr[1].str == "medium" && rs->get("default_effort")->str == "medium", "reasoning capabilities");
        }
        auto r = m.begin();
        check(latest(snapshot(m)).get("phase")->str == "queued", "queue");
        r->prefill(4096);
        check(latest(snapshot(m)).get("prompt_tokens")->num == 4096, "actual prompt count");
        check(latest(snapshot(m)).get("output_tokens")->kind == tqllm::Json::Null, "no invented output");
        check(latest(snapshot(m)).get("prefill_tokens_per_second")->kind == tqllm::Json::Null, "no invented prefill rate");
        {
            tqllm::PrefillObservation progress(tqserve::observe_prefill(r));
            tqllm::prefill_observer(2048,4096,1024);
            tqllm::prefill_observer(1024,4096,1024);
            check(latest(snapshot(m)).get("prefill_processed_tokens")->num==2048, "progress monotonic");
            tqllm::prefill_observer(5000,4096,0);
            tqllm::prefill_observer(3000,5000,0);
            check(latest(snapshot(m)).get("prefill_processed_tokens")->num==2048, "invalid progress rejected");
            check(latest(snapshot(m)).get("prefill_tokens_per_second")->num>0, "live prefill rate");
        }
        check(!tqllm::prefill_observer, "prefill callback scope restored");
        r->decoding(); r->tokens(20);
        r->timings(4096, 20, 100, 190, 30, 18);
        j = snapshot(m);
        check(std::fabs(latest(j).get("decode_tokens_per_second")->num - 100) < .001, "engine-rate denominator");
        check(latest(j).get("context_tokens")->num == 4116, "logical context count");
        // A thinking-budget continuation is still one request, with cumulative outputs and timings.
        r->prefill(4116); r->decoding(); r->tokens(5); r->timings(4116, 5, 50, 40, 8, 4);
        j = snapshot(m);
        check(latest(j).get("output_tokens")->num == 25, "multi-pass output");
        check(latest(j).get("decode_ms")->num == 230, "multi-pass timing");
        r->finish("cancelled"); r->tokens(1000); r->finish(); r.reset();
        check(latest(snapshot(m)).get("phase")->str == "cancelled", "terminal state immutable");
        {
            auto failed = m.begin();
        }
        check(latest(snapshot(m)).get("phase")->str == "failed", "abandoned request fails");
        auto active = m.begin();
        for (int i = 0; i < 100; ++i) m.begin()->finish();
        j = snapshot(m);
        check(j.get("requests")->arr.size() <= 33, "bounded completed history");
        check(j.get("requests")->arr.front().get("phase")->str == "queued", "active not evicted");
        active->finish();
        std::atomic<bool> done{false};
        auto parallel = m.begin();
        std::thread writer([&] { parallel->prefill(2000); parallel->decoding(); for (int n=0;n<1000;++n) parallel->tokens(n); parallel->finish(); done=true; });
        while (!done) check(snapshot(m).get("schema_version")->num == 1, "concurrent snapshot valid");
        writer.join();
        auto cached=m.begin(); cached->prefill(4096); cached->progress(4096,4096,3072);
        cached->decoding(); cached->timings(4096,1,1000,0,0,0);
        check(latest(snapshot(m)).get("prefill_tokens_per_second")->num==1024, "cached tokens excluded from rate");
        // Thinking-budget Pass 2 (1 closing token cached at 4096/4097): preserve Pass-1 cache count & cumulative rate.
        cached->prefill(4097); cached->progress(4097,4097,4096);
        cached->decoding(); cached->timings(4097,5,25,50,4,3);
        {
            const auto snap = latest(snapshot(m));
            check(snap.get("prefill_cached_tokens")->num == 3072, "multi-pass preserves Pass-1 cached count");
            const double expect_pf = (1024.0 + 1.0) * 1000.0 / 1025.0;
            check(std::fabs(snap.get("prefill_tokens_per_second")->num - expect_pf) < 0.01,
                  "multi-pass cumulative prefill rate");
        }
        cached->finish();
        // Tickets can outlive the monitor owner safely.
        std::shared_ptr<Monitor::Request> orphan;
        { Monitor temporary({}); orphan = temporary.begin(); }
        orphan.reset();
        {
            // Multi-GPU same-host live matching (NVIDIA + AMD hybrid, canonical PCI normalization,
            // 64+-char hostnames, pre-first-sample static capacity preservation) + strict cross-host
            // and unknown-host same-PCI isolation.
            check(!tqserve::same_pci_bus(" ", "\t"), "whitespace-only PCI strings never match");
            check(!tqserve::is_local_host("host-a", ""), "empty device host fails closed when local host is known");
            check(tqserve::is_local_host("host-a", "host-a"), "matching host is local");
            check(tqserve::is_local_host("", ""), "both empty hosts match");
            const std::string long_host(70, 'h');
            Monitor mg({"Multi GPU", "test", long_host, "0000:04:00.0", 32768, 1});
            mg.cluster({}, {
                {0, "0000:04:00.0", 0, 14, "Fallback 0", std::nullopt, 24.0 * (1ull << 30), long_host},
                {1, "0000:0e:00.0", 14, 32, "AMD Radeon AI PRO R9700", std::nullopt, 32.0 * (1ull << 30), long_host},
                {2, "0000:0B:00.0", 32, 40, "Fallback 2", std::nullopt, 24.0 * (1ull << 30), long_host},
                {3, "0000:04:00.0", 40, 64, "Remote GPU", std::nullopt, 48.0 * (1ull << 30), "host-b"},
                {4, "0000:04:00.0", 64, 80, "Unknown Host GPU", std::nullopt, 16.0 * (1ull << 30), ""},
            });
            // Before first hardware sample: static total_bytes stays intact for rank 0 and peers.
            {
                const auto pre = snapshot(mg);
                const auto & pdevs = pre.get("cluster")->get("devices")->arr;
                check(pdevs.size() == 5 &&
                      pdevs[0].get("total_bytes")->num == 24.0 * (1ull << 30) &&
                      pdevs[2].get("bus")->str == "0000:0b:00.0",
                      "pre-first-sample preserves total_bytes and canonicalizes PCI bus IDs");
            }
            Monitor::Hardware hw;
            hw.device_name = "NVIDIA GeForce RTX 3090";
            hw.gpu_percent = 95.0; hw.gpu_used_bytes = 22.0 * (1ull << 30); hw.gpu_total_bytes = 24.0 * (1ull << 30);
            hw.gpu_celsius = 51.0; hw.gpu_watts = 280.0;
            hw.gpus = {
                {"00000000:04:00.0", "NVIDIA GeForce RTX 3090", 95.0, 22.0 * (1ull << 30), 24.0 * (1ull << 30), 51.0, 280.0},
                {"0000:0E:00.0", "AMD Radeon AI PRO R9700", 89.0, 31.0 * (1ull << 30), 32.0 * (1ull << 30), 68.0, 215.0},
                {"0000:0b:00.0", "NVIDIA GeForce RTX 3090", 88.0, 20.5 * (1ull << 30), 24.0 * (1ull << 30), 67.0, 260.0},
            };
            mg.hardware(hw);
            const auto s = snapshot(mg);
            const auto & devs = s.get("cluster")->get("devices")->arr;
            check(devs.size() == 5, "five ranks reported");
            check(devs[0].get("name")->str == "NVIDIA GeForce RTX 3090" && devs[0].get("gpu_percent")->num == 95.0 &&
                  devs[0].get("gpu_celsius")->num == 51.0 && devs[0].get("gpu_watts")->num == 280.0 &&
                  devs[0].get("used_bytes")->num == 22.0 * (1ull << 30), "live rank 0 sample (8-digit normalized PCI + 70-char host)");
            check(devs[1].get("name")->str == "AMD Radeon AI PRO R9700" && devs[1].get("gpu_percent")->num == 89.0 &&
                  devs[1].get("gpu_celsius")->num == 68.0 && devs[1].get("gpu_watts")->num == 215.0 &&
                  devs[1].get("used_bytes")->num == 31.0 * (1ull << 30) &&
                  devs[1].get("layer_start")->num == 14 && devs[1].get("layer_end")->num == 32, "live AMD rank 1 sample");
            check(devs[2].get("name")->str == "NVIDIA GeForce RTX 3090" && devs[2].get("gpu_percent")->num == 88.0 &&
                  devs[2].get("gpu_celsius")->num == 67.0 && devs[2].get("gpu_watts")->num == 260.0 &&
                  devs[2].get("used_bytes")->num == 20.5 * (1ull << 30) &&
                  devs[2].get("layer_start")->num == 32 && devs[2].get("layer_end")->num == 40, "live rank 2 sample (case-insensitive PCI)");
            check(devs[3].get("host")->str == "host-b" && devs[3].get("name")->str == "Remote GPU" &&
                  devs[3].get("total_bytes")->num == 48.0 * (1ull << 30) &&
                  devs[3].get("used_bytes")->kind == tqllm::Json::Null &&
                  devs[3].get("gpu_percent")->kind == tqllm::Json::Null &&
                  devs[3].get("gpu_celsius")->kind == tqllm::Json::Null &&
                  devs[3].get("gpu_watts")->kind == tqllm::Json::Null, "remote host never receives local PCI readings");
            check(devs[4].get("host")->str.empty() && devs[4].get("name")->str == "Unknown Host GPU" &&
                  devs[4].get("total_bytes")->num == 16.0 * (1ull << 30) &&
                  devs[4].get("used_bytes")->kind == tqllm::Json::Null &&
                  devs[4].get("gpu_percent")->kind == tqllm::Json::Null, "empty device host fails closed and never receives local PCI readings");
            // Legacy single-GPU scalar Hardware (no gpus vector) still updates primary device.
            Monitor sg({"Single GPU", "test", "host-a", "0000:0A:00.0", 32768, 1});
            sg.cluster({}, {{0, "0000:0a:00.0", std::nullopt, std::nullopt, "", std::nullopt, std::nullopt, "host-a"}});
            Monitor::Hardware hw1;
            hw1.device_name = "Single Card"; hw1.gpu_percent = 40.0; hw1.gpu_used_bytes = 10.0 * (1ull << 30);
            hw1.gpu_total_bytes = 16.0 * (1ull << 30); hw1.gpu_celsius = 45.0; hw1.gpu_watts = 110.0;
            sg.hardware(hw1);
            const auto single = snapshot(sg);
            const auto & d0 = single.get("cluster")->get("devices")->arr[0];
            check(d0.get("name")->str == "Single Card" && d0.get("gpu_percent")->num == 40.0 &&
                  d0.get("used_bytes")->num == 10.0 * (1ull << 30) && d0.get("gpu_watts")->num == 110.0,
                  "legacy scalar hardware updates primary device");
        }
        {
            // Cross-platform MonitorHost fallback device_name works without a PCI device or NVML.
            tqserve::MonitorHost host({}, "", "Cross-Platform GPU");
            check(host.sample().device_name == "Cross-Platform GPU", "MonitorHost fallback device_name");
        }
#if defined(__linux__)
        {
            tqserve::MonitorServer same_port(m,"127.0.0.1",0,"test-key",{},0,false);
            check(same_port.port()==0,"sampler must not open a listener");
            auto route=[&](const std::string & path,const std::string & key) {
                int pair[2]; check(::socketpair(AF_UNIX,SOCK_STREAM,0,pair)==0,"socketpair");
                tqserve::Request req; req.method="GET"; req.path=path; req.authorization=key;
                check(!same_port.serve(pair[0],req),"GET ownership"); ::close(pair[0]);
                std::string data; char bytes[4096]; ssize_t n;
                while((n=::recv(pair[1],bytes,sizeof(bytes),0))>0)data.append(bytes,size_t(n));
                ::close(pair[1]); return data;
            };
            check(route("/","").find("200 OK")!=std::string::npos && route("/","").find("id=\"threadList\"")!=std::string::npos && route("/","").find("id=\"chatPrompt\"")!=std::string::npos,"same-port chat root");
            check(route("/chat","").find("id=\"threadList\"")!=std::string::npos,"same-port /chat");
            check(route("/chat/","").find("id=\"chatPrompt\"")!=std::string::npos,"same-port /chat/");
            check(route("/arena","").find("id=\"threadList\"")!=std::string::npos,"same-port /arena");
            check(route("/monitor","").find("200 OK")!=std::string::npos && route("/monitor","").find("id=\"chartLine\"")!=std::string::npos,"same-port page");
            check(route("/monitor/","").find("200 OK")!=std::string::npos,"trailing slash");
            check(route("/api/monitor/v1/snapshot","").find("401")!=std::string::npos,"same-port authentication");
            check(route("/api/monitor/v1/snapshot","Bearer test-key").find("200 OK")!=std::string::npos,"same-port metrics");
        }
        chat_proxy_gate();
        tqserve::MonitorServer server(m, "127.0.0.1", 0, "test-key");
        const auto html = get(server.port(), "/");
        check(html.find("200 OK") != std::string::npos && html.find("id=\"chatInput\"") != std::string::npos && html.find("id=\"chartLine\"") != std::string::npos &&
              html.find("script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:") != std::string::npos &&
              html.find("https:") == std::string::npos && html.find("frame-src") == std::string::npos, "embedded page");
        for (const char * p : {"/chat", "/chat/", "/arena", "/arena/"}) {
            const auto chat_html = get(server.port(), p);
            check(chat_html.find("200 OK") != std::string::npos && chat_html.find("id=\"threadList\"") != std::string::npos &&
                  chat_html.find("id=\"chatPrompt\"") != std::string::npos && chat_html.find("Content-Security-Policy:") != std::string::npos &&
                  chat_html.find("script-src 'unsafe-inline' 'unsafe-eval' https:") != std::string::npos &&
                  chat_html.find("worker-src blob: data:") != std::string::npos &&
                  chat_html.find("http://127.0.0.1:*") != std::string::npos &&
                  chat_html.find("frame-src 'self' blob: data: https:") != std::string::npos &&
                  chat_html.find("child-src 'self' blob: data:") != std::string::npos, "standalone chat page");
        }
        check(get(server.port(), "/api/monitor/v1/snapshot").find("401 Unauthorized") != std::string::npos, "auth enforced");
        const auto before = std::chrono::steady_clock::now();
        auto long_prefill = m.begin(); long_prefill->prefill(32768);
        // The inference owner is blocked; the HTTP listener must still answer from its snapshot.
        std::thread blocked([] { std::this_thread::sleep_for(std::chrono::milliseconds(500)); });
        const auto response = get(server.port(), "/api/monitor/v1/snapshot", "test-key");
        check(response.find("200 OK") != std::string::npos && response.find("prefill") != std::string::npos, "responsive during prefill");
        check(std::chrono::steady_clock::now() - before < std::chrono::milliseconds(400), "monitor blocked by inference");
        blocked.join();
        // Verify live speculative counters (drafted/accepted) surface during active decode before finish().
        long_prefill->decoding();
        long_prefill->tokens(12, 10, 8);
        const auto live_dec = get(server.port(), "/api/monitor/v1/snapshot", "test-key");
        check(live_dec.find("\"drafted\":10,\"accepted\":8") != std::string::npos, "live MTP counters during decode");
        long_prefill->finish();
        check(get(server.port(), "/health", "test-key").find("200 OK") != std::string::npos, "monitor health");
        check(get(server.port(), "/api/monitor/v1/snapshot?key=test-key").find("401 Unauthorized") != std::string::npos, "query keys rejected");
        check(get(server.port(), "/api/monitor/v1/snapshot", "test-key", "POST").find("405") != std::string::npos, "read only");
        check(response.find("test-key") == std::string::npos, "no credentials in snapshot");
        {
            Monitor fm({"Fixture unit", "fixture", "Test host", "", 32768, 2});
            FixtureController fixture{fm, boxes, {}, {}};
            fixture.apply("queued", 0);
            fixture.apply("", 1);  // simulated mid-truncation read must not finish or spawn a ghost request
            fixture.apply("cluster-shift", 2);
            const auto reqs = snapshot(fm).get("requests")->arr;
            check(reqs.size() == 1 && reqs[0].get("phase")->str == "complete", "empty fixture mode spawned ghost request");
        }
        {
            // Linux PCI/DRM sysfs fallback in MonitorHost::sample_sysfs (4/8-digit PCI domains, hwmon temp/power,
            // fallbacks, malformed/out-of-range rejection, and genuine path-traversal rejection).
            namespace fs = std::filesystem;
            const fs::path root = fs::temp_directory_path() / ("tqllm-monitor-sysfs-" + std::to_string(::getpid()));
            struct DirCleanup {
                fs::path p;
                ~DirCleanup() { std::error_code ec; fs::remove_all(p, ec); }
            } cleanup{root};
            std::error_code ec;
            fs::remove_all(root, ec);
            auto write_file = [](const fs::path & p, const std::string & content) {
                fs::create_directories(p.parent_path());
                std::ofstream out(p);
                out << content;
            };

            const fs::path dev1 = root / "0000:0e:00.0";
            write_file(dev1 / "gpu_busy_percent", "87\n");
            write_file(dev1 / "mem_info_vram_used", "32000000000\n");
            write_file(dev1 / "mem_info_vram_total", "34208743424\n");
            write_file(dev1 / "hwmon" / "hwmon5" / "temp1_input", "63500\n");
            write_file(dev1 / "hwmon" / "hwmon5" / "power1_average", "231500000\n");
            {
                Monitor::Hardware h;
                check(tqserve::MonitorHost::sample_sysfs(root, " 00000000:0E:00.0 ", h), "sysfs 8-digit PCI lookup");
                check(h.device_name.empty(), "missing product_name leaves device_name empty for fallback");
                check(h.gpu_percent && std::fabs(*h.gpu_percent - 87.0) < 1e-6, "sysfs gpu_busy_percent");
                check(h.gpu_used_bytes && std::fabs(*h.gpu_used_bytes - 32000000000.0) < 1.0, "sysfs vram used");
                check(h.gpu_total_bytes && std::fabs(*h.gpu_total_bytes - 34208743424.0) < 1.0, "sysfs vram total");
                check(h.gpu_celsius && std::fabs(*h.gpu_celsius - 63.5) < 1e-6, "sysfs hwmon temp1_input");
                check(h.gpu_watts && std::fabs(*h.gpu_watts - 231.5) < 1e-6, "sysfs hwmon power1_average");
            }

            // 32-bit PCI domain > 0xFFFF (formatted as 5 hex digits in Linux sysfs).
            const fs::path dev_dom = root / "10000:0e:00.0";
            write_file(dev_dom / "gpu_busy_percent", "42\n");
            for (const char * id : {"00010000:0E:00.0", "10000:0E:00.0"}) {
                Monitor::Hardware h;
                check(tqserve::MonitorHost::sample_sysfs(root, id, h) &&
                      h.gpu_percent && std::fabs(*h.gpu_percent - 42.0) < 1e-6, "sysfs 32-bit PCI domain");
            }

            // product_name, invalid temp1 -> valid temp2 fallback, power1_input fallback, numeric hwmon2 < hwmon10,
            // and non-hwmon directory ignored.
            const fs::path dev2 = root / "0000:0a:00.0";
            write_file(dev2 / "product_name", "  Sysfs Product Name  \n");
            write_file(dev2 / "hwmon" / "other" / "temp1_input", "99000\n");
            write_file(dev2 / "hwmon" / "hwmon10" / "temp1_input", "88000\n");
            write_file(dev2 / "hwmon" / "hwmon2" / "temp1_input", "400000\n");  // out-of-range -> fall back to temp2
            write_file(dev2 / "hwmon" / "hwmon2" / "temp2_input", "-10000\n"); // valid negative temp (-10 C)
            write_file(dev2 / "hwmon" / "hwmon2" / "power1_input", "145000000\n");
            {
                Monitor::Hardware h;
                check(tqserve::MonitorHost::sample_sysfs(root, "0000:0A:00.0", h), "sysfs 4-digit PCI lookup");
                check(h.device_name == "Sysfs Product Name", "sysfs product_name trimmed");
                check(h.gpu_celsius && std::fabs(*h.gpu_celsius - (-10.0)) < 1e-6, "sysfs numeric hwmon + temp2 fallback");
                check(h.gpu_watts && std::fabs(*h.gpu_watts - 145.0) < 1e-6, "sysfs power1_input fallback");
                check(!h.gpu_percent && !h.gpu_used_bytes && !h.gpu_total_bytes, "missing sysfs metrics stay null");
            }

            // Malformed / out-of-range / overflow / excess-used rejection.
            const fs::path dev3 = root / "0000:0b:00.0";
            write_file(dev3 / "gpu_busy_percent", "150\n");
            write_file(dev3 / "mem_info_vram_used", "100\n");
            write_file(dev3 / "mem_info_vram_total", "50\n");
            write_file(dev3 / "hwmon" / "hwmon1" / "temp1_input", "-200000\n");
            write_file(dev3 / "hwmon" / "hwmon1" / "power1_average", "10000000001\n");
            {
                Monitor::Hardware h;
                check(tqserve::MonitorHost::sample_sysfs(root, "0000:0b:00.0", h), "sysfs dev3 lookup");
                check(!h.gpu_percent && !h.gpu_used_bytes && !h.gpu_total_bytes && !h.gpu_celsius && !h.gpu_watts,
                      "out-of-range and used > total sysfs values rejected");
            }
            const fs::path dev4 = root / "0000:0c:00.0";
            write_file(dev4 / "gpu_busy_percent", "+87\n");
            write_file(dev4 / "mem_info_vram_used", "87abc\n");
            write_file(dev4 / "mem_info_vram_total", "99999999999999999999999\n");
            write_file(dev4 / "hwmon" / "hwmon1" / "temp1_input", "notanumber\n");
            write_file(dev4 / "hwmon" / "hwmon1" / "power1_average", "-500\n");
            {
                Monitor::Hardware h;
                check(tqserve::MonitorHost::sample_sysfs(root, "0000:0c:00.0", h), "sysfs dev4 lookup");
                check(!h.gpu_percent && !h.gpu_used_bytes && !h.gpu_total_bytes && !h.gpu_celsius && !h.gpu_watts,
                      "malformed, signed, trailing-garbage, and overflowing sysfs values rejected");
            }

            // Genuine path-traversal rejection: (root / "sub") / "../0000:0e:00.0" resolves to populated dev1!
            const fs::path sub = root / "sub";
            fs::create_directories(sub);
            {
                Monitor::Hardware h;
                check(!tqserve::MonitorHost::sample_sysfs(sub, "../0000:0e:00.0", h) && !h.gpu_percent,
                      "path traversal PCI id genuinely rejected");
            }

            // Multi-GPU MonitorHost sysfs sampling: deduplicates equivalent PCI IDs, preserves per-device
            // fallback_name when sysfs product_name is absent (e.g. AMD R9700), and mirrors explicit primary_bus
            // (never promoting a secondary GPU when primary_bus is empty).
            {
                tqserve::MonitorHost multi(
                    {
                        {" 00000000:0E:00.0 ", "AMD Radeon AI PRO R9700"},
                        {"0000:0A:00.0", "Ignored Fallback"},
                        {"0000:0e:00.0", "Duplicate Ignored"},
                    },
                    "0000:0E:00.0", "AMD Radeon AI PRO R9700", root);
                const auto mh = multi.sample();
                check(mh.gpus.size() == 2, "multi-GPU sysfs deduplicates equivalent PCI bus IDs");
                check(mh.device_name == "AMD Radeon AI PRO R9700" &&
                      mh.gpu_percent && std::fabs(*mh.gpu_percent - 87.0) < 1e-6 &&
                      mh.gpu_celsius && std::fabs(*mh.gpu_celsius - 63.5) < 1e-6 &&
                      mh.gpu_watts && std::fabs(*mh.gpu_watts - 231.5) < 1e-6,
                      "multi-GPU sysfs mirrors explicit primary_bus into top-level hardware");
                check(mh.gpus[0].device_name == "AMD Radeon AI PRO R9700" &&
                      mh.gpus[0].gpu_used_bytes && std::fabs(*mh.gpus[0].gpu_used_bytes - 32000000000.0) < 1.0 &&
                      mh.gpus[0].gpu_total_bytes && std::fabs(*mh.gpus[0].gpu_total_bytes - 34208743424.0) < 1.0,
                      "multi-GPU sysfs GPU 0 uses per-device fallback_name");
                check(mh.gpus[1].device_name == "Sysfs Product Name" &&
                      mh.gpus[1].gpu_celsius && std::fabs(*mh.gpus[1].gpu_celsius - (-10.0)) < 1e-6 &&
                      mh.gpus[1].gpu_watts && std::fabs(*mh.gpus[1].gpu_watts - 145.0) < 1e-6 &&
                      !mh.gpus[1].gpu_percent && !mh.gpus[1].gpu_used_bytes,
                      "multi-GPU sysfs GPU 1 uses product_name and keeps missing metrics null");

                tqserve::MonitorHost no_primary({{"0000:0e:00.0", "Secondary Card"}}, "", "Primary Fallback", root);
                const auto np_hw = no_primary.sample();
                check(np_hw.gpus.size() == 1 && !np_hw.gpu_percent && !np_hw.gpu_used_bytes &&
                      !np_hw.gpu_celsius && !np_hw.gpu_watts && np_hw.device_name == "Primary Fallback",
                      "missing primary_bus never promotes secondary GPU into top-level scalar hardware");
            }

            // MonitorServer forwards fallback device_name without opening a TCP listener.
            {
                Monitor dm({"Fallback name test", "fixture", "Test host", "", 2048, 1});
                tqserve::MonitorServer ds(dm, "127.0.0.1", 0, "k", {}, 0, false, "Explicit Device Name");
                bool seen_name = false;
                for (int i = 0; i < 200 && !seen_name; ++i) {
                    seen_name = snapshot(dm).get("hardware")->get("device_name")->str == "Explicit Device Name";
                    if (!seen_name) std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                check(seen_name, "MonitorServer forwards fallback device_name to MonitorHost");
            }
        }
        {
            // tqnet::peer_closed: idle -> false, pipelined byte -> false (not consumed), closed -> true
            int pair[2]; check(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "peer_closed socketpair");
            check(!tqnet::peer_closed(-1), "peer_closed ignores invalid fd");
            check(!tqnet::peer_closed(pair[0]), "peer_closed false on idle socket");
            check(::send(pair[1], "x", 1, 0) == 1, "peer_closed send pipelined byte");
            check(!tqnet::peer_closed(pair[0]), "peer_closed false when readable bytes are buffered");
            char b = 0; check(::recv(pair[0], &b, 1, 0) == 1 && b == 'x', "peer_closed peek did not consume byte");
            ::close(pair[1]);
            check(tqnet::peer_closed(pair[0]), "peer_closed true after peer close");
            ::close(pair[0]);
        }
#endif
        std::cout << "monitor: all checks passed\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << "monitor: " << e.what() << '\n'; return 1; }
}
