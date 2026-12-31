// Pure CPU unit tests for AMD ROCm/HIP device capability rules (src/backends/hip/hip_caps_rules.hpp).
#include "hip_caps_rules.hpp"

#include <cstdio>

int main() {
    using tqllm::DeviceCaps;
    using tqllm::hip_device_caps_of;
    using tqllm::hip_is_gfx12_arch;
    using tqllm::hip_is_wave32_rdna_arch;
    using tqllm::hip_mxfp8_wmma_supported;

    static_assert(hip_is_wave32_rdna_arch("gfx1100"));
    static_assert(hip_is_wave32_rdna_arch("gfx1201"));
    static_assert(hip_is_wave32_rdna_arch("gfx1201:sramecc-:xnack-"));
    static_assert(!hip_is_wave32_rdna_arch("gfx90a"));
    static_assert(!hip_is_wave32_rdna_arch("gfx942"));
    static_assert(!hip_is_wave32_rdna_arch("gfx1030"));
    static_assert(!hip_is_gfx12_arch("gfx1100"));
    static_assert(hip_is_gfx12_arch("gfx1200"));
    static_assert(hip_is_gfx12_arch("gfx1201"));
    static_assert(hip_is_gfx12_arch("gfx1201:sramecc-:xnack-"));
    static_assert(hip_is_gfx12_arch("gfx1201:"));
    static_assert(!hip_is_gfx12_arch(""));
    static_assert(!hip_is_gfx12_arch("gfx120"));
    static_assert(!hip_is_gfx12_arch("gfx12010"));
    static_assert(!hip_is_gfx12_arch("gfx942"));
    static_assert(!hip_is_gfx12_arch("gfx12zz"));
    static_assert(hip_mxfp8_wmma_supported("gfx1201", 32));
    static_assert(hip_mxfp8_wmma_supported("gfx1201:sramecc-:xnack-", 32));
    static_assert(!hip_mxfp8_wmma_supported("gfx1201", 64));
    static_assert(!hip_mxfp8_wmma_supported("gfx1100", 32));

    int fails = 0;
    auto check = [&](bool ok, const char * name) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", name);
            ++fails;
        }
    };

    const char * supported[] = {
        "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151",
        "gfx1200", "gfx1201", "gfx1100:xnack-", "gfx1201:sramecc-:xnack-",
    };
    for (const char * arch : supported) {
        check(hip_is_wave32_rdna_arch(arch), arch);
        const DeviceCaps c = hip_device_caps_of(arch, 64, 32);
        check(c.cc == 0 && c.sm_count == 64 && !c.mma_m16n8 && !c.ldmatrix && c.dp4a && c.bf16 &&
                  !c.graph_side_branches,
              arch);
    }

    const char * refused[] = {
        "", "gfx", "gfx900", "gfx906", "gfx908", "gfx90a", "gfx90a:sramecc+:xnack-",
        "gfx942", "gfx1010", "gfx1030", "gfx120", "gfx12010", "gfx1300", "sm_86", "gfx12zz",
    };
    for (const char * arch : refused) {
        check(!hip_is_wave32_rdna_arch(arch), arch);
        const DeviceCaps c = hip_device_caps_of(arch, 64, 32);
        check(c.cc == 0 && c.sm_count == 0 && !c.mma_m16n8 && !c.ldmatrix && !c.dp4a && !c.bf16 &&
                  !c.graph_side_branches,
              arch);
    }

    // Wave64 warp size is refused even if the arch string were valid.
    const DeviceCaps w64 = hip_device_caps_of("gfx1201", 64, 64);
    check(w64.sm_count == 0 && !w64.dp4a && !w64.bf16 && !w64.mma_m16n8 && !w64.graph_side_branches,
          "wave64 warp size refused");

    // Negative CU count clamps safely to 0.
    const DeviceCaps neg_cu = hip_device_caps_of("gfx1201", -4, 32);
    check(neg_cu.sm_count == 0 && neg_cu.dp4a && neg_cu.bf16 && !neg_cu.mma_m16n8 && !neg_cu.graph_side_branches,
          "negative CU count clamped");

    if (fails) return 1;
    std::puts("PASS: hip_caps_rules");
    return 0;
}
