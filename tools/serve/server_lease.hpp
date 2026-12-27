#pragma once
// Local loopback discovery lease for tqArena (~/.local/state/tqllm/servers/<port>.json).
// User-only mode 0600 regular file written via atomic temp-file + fsync + rename and unlinked on exit.
// Contains zero credentials or URLs; Arena verifies PID liveness, 0600 ownership, and /v1/models independently.
#include "json_out.hpp"
#include "os_file.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#ifndef _WIN32
#include <unistd.h>
#else
#include <io.h>
#endif

namespace tqserve {

inline bool server_lease_host_eligible(const std::string & host) noexcept {
    return host == "127.0.0.1" || host == "localhost";
}

struct ServerLeaseInfo {
    int pid = 0;
    std::string host = "127.0.0.1";
    uint32_t port = 0;
    std::string model_id;
    uint32_t requested_context = 0;
    uint32_t active_context = 0;
    bool reduced_context_consented = false;
};

inline std::string default_server_lease_dir() {
    const char * home = std::getenv("HOME");
#ifdef _WIN32
    if (!home || !*home) home = std::getenv("USERPROFILE");
#endif
    if (!home || !*home) return {};
    std::string base(home);
    while (base.size() > 1 && (base.back() == '/' || base.back() == '\\')) base.pop_back();
    return base + "/.local/state/tqllm/servers";
}

inline std::string format_server_lease_json(const ServerLeaseInfo & info) {
    if (info.pid <= 0) throw std::invalid_argument("server lease: pid must be > 0");
    if (info.port == 0 || info.port > 65535) throw std::invalid_argument("server lease: port must be 1..65535");
    if (info.host.empty()) throw std::invalid_argument("server lease: host must not be empty");
    if (info.model_id.empty()) throw std::invalid_argument("server lease: model_id must not be empty");
    if (info.requested_context == 0 || info.active_context == 0)
        throw std::invalid_argument("server lease: context values must be > 0");

    const std::string norm_host = (info.host == "localhost") ? std::string("127.0.0.1") : info.host;
    std::string out = "{\"pid\":" + std::to_string(info.pid) + ",\"host\":";
    jstr(out, norm_host);
    out += ",\"port\":" + std::to_string(info.port) + ",\"model_id\":";
    jstr(out, info.model_id);
    out += ",\"requested_context\":" + std::to_string(info.requested_context);
    out += ",\"active_context\":" + std::to_string(info.active_context);
    out += ",\"reduced_context_consented\":";
    out += (info.reduced_context_consented ? "true" : "false");
    out += "}\n";
    return out;
}

class ServerLease {
public:
    ServerLease() = default;
    ServerLease(const ServerLease &) = delete;
    ServerLease & operator=(const ServerLease &) = delete;

    ServerLease(ServerLease && o) noexcept : path_(std::move(o.path_)), pid_(o.pid_) {
        o.path_.clear();
        o.pid_ = 0;
    }
    ServerLease & operator=(ServerLease && o) noexcept {
        if (this != &o) {
            release();
            path_ = std::move(o.path_);
            pid_ = o.pid_;
            o.path_.clear();
            o.pid_ = 0;
        }
        return *this;
    }

    ~ServerLease() noexcept { release(); }

    void write(const std::string & dir, const ServerLeaseInfo & info) {
        release();
        const std::string filename = std::to_string(info.port) + ".json";
        const std::string body = format_server_lease_json(info);
        tqllm::os::write_user_only_atomic(dir, filename, body);
        path_ = dir + "/" + filename;
        pid_ = info.pid;
        set_active_async_path(path_.c_str());
    }

    bool try_write(const std::string & dir, const ServerLeaseInfo & info, std::string * err = nullptr) noexcept {
        if (dir.empty()) return false;
        try {
            write(dir, info);
            return true;
        } catch (const std::exception & e) {
            if (err) *err = e.what();
            return false;
        } catch (...) {
            if (err) *err = "unknown error";
            return false;
        }
    }

    const std::string & path() const noexcept { return path_; }

    void release() noexcept {
        if (path_.empty()) return;
        const std::string cur = path_;
        const int cur_pid = pid_;
        path_.clear();
        pid_ = 0;
        clear_active_async_path_if(cur.c_str());
        try {
            std::ifstream in(cur, std::ios::binary);
            if (!in) return;
            std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            in.close();
            if (raw.size() <= 16384) {
                const auto j = tqllm::parse_json(raw);
                const auto * p = (j.kind == tqllm::Json::Object) ? j.get("pid") : nullptr;
                if (p && p->kind == tqllm::Json::Number && p->num != double(cur_pid)) {
                    return;  // another server process already replaced this port's lease
                }
            }
        } catch (...) {
        }
        (void) tqllm::os::unlink_file(cur);
    }

    static void unlink_active_async_safe() noexcept {
        char * buf = active_async_buf();
        if (buf[0] != '\0') {
#ifndef _WIN32
            (void) ::unlink(buf);
#else
            (void) ::_unlink(buf);
#endif
            buf[0] = '\0';
        }
    }

private:
    static constexpr size_t kAsyncPathCap = 1024;
    static char * active_async_buf() noexcept {
        static char buf[kAsyncPathCap] = {};
        return buf;
    }
    static void set_active_async_path(const char * p) noexcept {
        char * buf = active_async_buf();
        if (!p || std::strlen(p) >= kAsyncPathCap) {
            buf[0] = '\0';
            return;
        }
        std::strcpy(buf, p);
    }
    static void clear_active_async_path_if(const char * p) noexcept {
        char * buf = active_async_buf();
        if (p && std::strcmp(buf, p) == 0) buf[0] = '\0';
    }

    std::string path_;
    int pid_ = 0;
};

}  // namespace tqserve
