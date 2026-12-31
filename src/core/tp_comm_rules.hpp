#pragma once
// Pure multi-process TpComm transport negotiation rules (no CUDA, NCCL, or sockets).
#include <cstddef>
#include <cstdint>
#if __cplusplus >= 202002L || (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L)
#include <span>
#endif
#include <string>

namespace tqllm {

enum class TpTransportChoice { Host, Nccl };
enum class TpTeardownAction { Destroy, Abort };

#if __cplusplus >= 202002L || (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L)
// Select the multi-process data transport from each rank's reported NCCL version (0 = unavailable in that rank's build).
// Ranks must agree on the engine commit and protocol. NCCL is selected automatically when at least two ranks are present
// and every rank reports the same positive NCCL version; otherwise all ranks use pinned host memory over TCP.
constexpr TpTransportChoice choose_tp_transport(std::span<const int32_t> nccl_versions) noexcept {
    if (nccl_versions.size() < 2 || nccl_versions[0] <= 0) return TpTransportChoice::Host;
    const int32_t v0 = nccl_versions[0];
    for (int32_t v : nccl_versions) {
        if (v != v0) return TpTransportChoice::Host;
    }
    return TpTransportChoice::Nccl;
}
#endif

// Decide whether communicator teardown may enter the collective ncclCommDestroy barrier or must abort locally.
// Only an explicit clean stop with no abort flag and no new uncaught exception unwinding may call ncclCommDestroy.
constexpr TpTeardownAction choose_nccl_teardown(bool aborted, bool clean_stop, int uncaught_now,
                                                int uncaught_at_ctor) noexcept {
    if (aborted || !clean_stop || uncaught_now > uncaught_at_ctor) return TpTeardownAction::Abort;
    return TpTeardownAction::Destroy;
}

// Format a card-OOM message that always retains lowercase "out of memory" so fit_try_load() classifies it as OOM.
inline std::string format_card_oom_error(size_t free_bytes, size_t total_bytes, const char * site = nullptr) {
    std::string msg = "out of memory: GPU card has too little free memory";
    if (total_bytes > 0) {
        msg += " (" + std::to_string(free_bytes >> 20) + " MiB free of " +
               std::to_string(total_bytes >> 20) + " MiB)";
    }
    if (site && *site) {
        msg += " (";
        msg += site;
        msg += ")";
    }
    return msg;
}

}  // namespace tqllm
