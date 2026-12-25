// A card the build has no GPU code for (V100 with the 3.8.0 pip wheel: "RoPE position table: launch failed" after a full load).
// Built twice from the same sources: TQLLM_FOREIGN_ARCH=75 (86, ...) for that architecture alone, skipped on a card that can run it, and with the
// build's own architectures, where the check must stay silent.
#include "device_code.hpp"
#include "qwen4exp_kernels.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>

static int bad = 0;
static void expect(const char * what, bool ok) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    bad += !ok;
}
template <class F> static std::string thrown(F && f) {
    try { f(); } catch (const std::exception & e) { return e.what(); }
    return {};
}
int main() {
    using V = std::vector<int>;
    expect("one card: the current one", tqllm::cards_in_use(1, 4, false, false, false, 0) == V{1});
    expect("--split layer: every visible card", tqllm::cards_in_use(0, 3, true, false, false, 0) == V{0, 1, 2});
    expect("--split layer --split-at with one cut: two cards", tqllm::cards_in_use(0, 3, true, false, false, 1) == V{0, 1});
    expect("--split tp: two cards", tqllm::cards_in_use(0, 3, false, true, false, 0) == V{0, 1});
    expect("one process per rank: its own card", tqllm::cards_in_use(1, 2, true, false, true, 0) == V{1});
    expect("a card no build supports is not sent to a source build",
           tqllm::missing_gpu_code_message("GT 1030", 6, 1).find("CMAKE_CUDA_ARCHITECTURES") == std::string::npos);
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::puts("SKIP: no CUDA device"); return bad ? 1 : 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
#if TQLLM_FOREIGN_ARCH
    if (prop.major == TQLLM_FOREIGN_ARCH / 10 && prop.minor >= TQLLM_FOREIGN_ARCH % 10) {  // real code runs on the same major, minor or later
        std::printf("SKIP: %s (compute capability %d.%d) runs sm_%d code\n", prop.name, prop.major, prop.minor, TQLLM_FOREIGN_ARCH);
        return bad ? 1 : 77;
    }
#endif
    const std::string refused = thrown([] { tqllm::require_gpu_code({0}); });
    std::printf("%s, compute capability %d.%d: %s\n", prop.name, prop.major, prop.minor, refused.empty() ? "accepted" : refused.c_str());
#if TQLLM_FOREIGN_ARCH
    expect("refused with the card's name", refused.find(std::string("no GPU code for ") + prop.name) != std::string::npos);
    expect("the way out is named", refused.find("-DCMAKE_CUDA_ARCHITECTURES=" + std::to_string(prop.major) + std::to_string(prop.minor)) != std::string::npos);
    expect("no error stays behind the check", cudaPeekAtLastError() == cudaSuccess);
    size_t before = 0, after = 0, total = 0;
    cudaMemGetInfo(&before, &total);
    std::string msg;
    for (int i = 0; i < 3; ++i) msg = thrown([] { tqllm_cuda::fn_rope_positions(140000, 64, 1e7f, nullptr); });
    std::printf("table: %s\n", msg.c_str());
    expect("the failed launch names CUDA's reason", msg.find(cudaGetErrorString(cudaErrorNoKernelImageForDevice)) != std::string::npos);
    expect("no error stays behind the launch", cudaPeekAtLastError() == cudaSuccess);
    cudaMemGetInfo(&after, &total);
    expect("the table's memory is freed (108 MiB stayed in 3.8.0)", before < after + (size_t(8) << 20));
#else
    expect("a card this build has code for is accepted", refused.empty());
    expect("its table is built", thrown([] { if (!tqllm_cuda::fn_rope_positions(8191, 64, 1e7f, nullptr)) throw std::runtime_error("null"); }).empty());
#endif
    std::puts(bad ? "DEVICE_CODE FAIL" : "DEVICE_CODE PASS");
    return bad != 0;
}
