#pragma once
// Pure multi-process TpComm transport negotiation rules (no CUDA, NCCL, or sockets).
#include <cstdint>
#include <span>

namespace tqllm {

enum class TpTransportChoice { Host, Nccl };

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

}  // namespace tqllm
