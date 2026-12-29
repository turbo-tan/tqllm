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
    std::puts("PASS: tp_comm_rules");
    return 0;
}
