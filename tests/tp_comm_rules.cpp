// Pure CPU unit tests for automatic multi-process TpComm transport negotiation (src/core/tp_comm_rules.hpp).
#include "tp_comm_rules.hpp"

#include <array>
#include <cstdio>
#include <vector>

int main() {
    using tqllm::TpTransportChoice;
    using tqllm::choose_tp_transport;

    constexpr std::array<int32_t, 2> kSame = {22605, 22605};
    constexpr std::array<int32_t, 2> kMixed = {22605, 0};
    static_assert(choose_tp_transport(kSame) == TpTransportChoice::Nccl);
    static_assert(choose_tp_transport(kMixed) == TpTransportChoice::Host);

    struct Case {
        const char * name;
        std::vector<int32_t> nccl_versions;
        TpTransportChoice expected;
    };
    const Case cases[] = {
        {"empty falls back to host", {}, TpTransportChoice::Host},
        {"single rank with nccl falls back to host", {22605}, TpTransportChoice::Host},
        {"all ranks without nccl", {0, 0}, TpTransportChoice::Host},
        {"negative versions fall back to host", {-1, -1}, TpTransportChoice::Host},
        {"mixed positive and negative falls back to host", {22605, -1}, TpTransportChoice::Host},
        {"homogeneous nccl (2)", {22605, 22605}, TpTransportChoice::Nccl},
        {"homogeneous nccl (3)", {22605, 22605, 22605}, TpTransportChoice::Nccl},
        {"mixed nccl rank 0 + host rank 1", {22605, 0}, TpTransportChoice::Host},
        {"mixed host rank 0 + nccl rank 1", {0, 22605}, TpTransportChoice::Host},
        {"mixed 3 ranks: middle host", {22605, 0, 22605}, TpTransportChoice::Host},
        {"mixed 3 ranks: last host", {22605, 22605, 0}, TpTransportChoice::Host},
        {"mismatched nccl versions (2)", {22605, 22501}, TpTransportChoice::Host},
        {"mismatched nccl versions (3)", {22605, 22605, 22501}, TpTransportChoice::Host},
    };
    for (const Case & c : cases) {
        if (choose_tp_transport(c.nccl_versions) != c.expected) {
            std::fprintf(stderr, "FAIL: %s\n", c.name);
            return 1;
        }
    }

    using tqllm::TpTeardownAction;
    using tqllm::choose_nccl_teardown;
    static_assert(choose_nccl_teardown(false, true, 0, 0) == TpTeardownAction::Destroy);
    static_assert(choose_nccl_teardown(false, false, 0, 0) == TpTeardownAction::Abort);
    static_assert(choose_nccl_teardown(true, true, 0, 0) == TpTeardownAction::Abort);
    static_assert(choose_nccl_teardown(false, true, 1, 0) == TpTeardownAction::Abort);
    static_assert(choose_nccl_teardown(false, true, 1, 1) == TpTeardownAction::Destroy);

    const std::string oom_mem = tqllm::format_card_oom_error(size_t(512) << 20, size_t(24576) << 20, "fn_engine_load.cpp:201");
    if (oom_mem.find("out of memory") == std::string::npos ||
        oom_mem.find("too little free memory") == std::string::npos ||
        oom_mem.find("512 MiB free of 24576 MiB") == std::string::npos ||
        oom_mem.find("fn_engine_load.cpp:201") == std::string::npos) {
        std::fprintf(stderr, "FAIL: format_card_oom_error with totals: %s\n", oom_mem.c_str());
        return 1;
    }
    const std::string oom_min = tqllm::format_card_oom_error(0, 0);
    if (oom_min.find("out of memory") == std::string::npos ||
        oom_min.find("too little free memory") == std::string::npos ||
        oom_min.find("MiB") != std::string::npos) {
        std::fprintf(stderr, "FAIL: format_card_oom_error without totals: %s\n", oom_min.c_str());
        return 1;
    }
    std::puts("PASS: tp_comm_rules");
    return 0;
}
