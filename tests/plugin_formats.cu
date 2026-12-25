// Weight-format plugins (ABI 2, src/formats/weight/plugin_format.hpp) with the example plugins of tests/plugins/:
//   new PATH      a new type loads, passes the contract, and serves matrices of its type
//   patch PATH    an exact I8H patch applies: Q8_0 matrices run on the patched format, byte-identical to the built-in
//   refuse PATH   a plugin with a wrong CPU reference / a false exact claim is refused at load, naming why
#include "formats/weight/plugin_format.hpp"
#include "formats/weight/quant_kernels.cuh"
#include "formats/weight/weight_format.hpp"
#include "gguf.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
bool test_patched_expert_dedup(const tqllm::WeightFormat * i8h) {
    // Exercise PluginPatch delegation and Mat::fmt unwrapping on a real Q8_0 (I8H) routed-expert bank:
    // expert_matvec_dedup and expert_matvec_dedup2 must run through the patched format and match n=1 bit-for-bit.
    if (!i8h || !i8h->has_expert_matvec() || !i8h->has_expert_dedup()) return false;
    const int E = 2, rows = 32, cols = 256, n = 2, topk = 2, A = n * topk;
    const size_t nblk = size_t(E) * size_t(rows) * size_t(cols / 32);
    std::vector<char> raw(nblk * 34u, 0);
    const __half scale = __float2half(0.05f);
    for (size_t b = 0; b < nblk; ++b) {
        std::memcpy(raw.data() + b * 34u, &scale, 2);
        for (int j = 0; j < 32; ++j) raw[b * 34u + 2u + size_t(j)] = static_cast<char>(((int(b) * 7 + j * 3) % 19) - 9);
    }
    std::vector<void *> dev_allocs;
    auto free_all = [&] { for (void * p : dev_allocs) cudaFree(p); };
    tqllm::Upload up = [&](const void * h, size_t nb) -> const void * {
        void * d = nullptr;
        if (cudaMalloc(&d, nb) != cudaSuccess || cudaMemcpy(d, h, nb, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (d) cudaFree(d);
            throw std::runtime_error("plugin test: device upload failed");
        }
        dev_allocs.push_back(d);
        return d;
    };
    const tqllm::Mat m = tqllm::weight_format(8)->load(raw, E * rows, cols, up, nullptr);
    if (m.fmt != i8h) { free_all(); return false; }

    std::vector<__half> hx(size_t(n) * size_t(cols));
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(float((int(i * 13) % 17) - 8) * 0.1f);
    const std::vector<int> ids = {0, 1, 1, 0};  // tok 0 -> {0,1}, tok 1 -> {1,0}
    constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
    std::vector<int> dm(size_t(2) * size_t(DS), 0);
    dm[0] = 0; dm[1] = 2; dm[2] = 0; dm[3] = 1; dm[2 + DC] = 0; dm[3 + DC] = 3;
    dm[DS + 0] = 1; dm[DS + 1] = 2; dm[DS + 2] = 0; dm[DS + 3] = 1; dm[DS + 2 + DC] = 1; dm[DS + 3 + DC] = 2;

    const auto * dx = static_cast<const __half *>(up(hx.data(), hx.size() * sizeof(__half)));
    const auto * d_ids = static_cast<const int *>(up(ids.data(), ids.size() * sizeof(int)));
    const auto * d_dm = static_cast<const int *>(up(dm.data(), dm.size() * sizeof(int)));
    const size_t el = size_t(A) * size_t(rows);
    __nv_bfloat16 * y_ref = nullptr, * y_d1 = nullptr, * y_da = nullptr, * y_db = nullptr;
    for (auto ** p : {&y_ref, &y_d1, &y_da, &y_db}) {
        if (cudaMalloc(p, el * sizeof(__nv_bfloat16)) != cudaSuccess) { free_all(); return false; }
        dev_allocs.push_back(*p);
        cudaMemset(*p, 0xA5, el * sizeof(__nv_bfloat16));
    }
    i8h->expert_matvec(m, dx, y_ref, rows, d_ids, n, topk, false, nullptr);
    i8h->expert_matvec_dedup(m, dx, y_d1, rows, d_dm, 2, nullptr);
    i8h->expert_matvec_dedup2(m, m, dx, y_da, y_db, rows, d_dm, 2, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { free_all(); return false; }
    std::vector<uint16_t> hr(el), h1(el), ha(el), hb(el);
    cudaMemcpy(hr.data(), y_ref, el * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h1.data(), y_d1, el * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ha.data(), y_da, el * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), y_db, el * 2, cudaMemcpyDeviceToHost);
    free_all();
    return hr == h1 && hr == ha && hr == hb;
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: test-plugin-formats new|patch|refuse PLUGIN.so EXPECTED\n"); return 2; }
    const std::string mode = argv[1], path = argv[2], expect = argv[3];
    try {
        const auto * builtin_i8h = tqllm::weight_format(1000);
        const tqllm::PluginInfo info = tqllm::load_plugin(path);
        if (mode == "refuse") { std::printf("PLUGIN FAIL: %s was not refused\n", path.c_str()); return 1; }
        if (mode == "new") {
            const auto * f = tqllm::weight_format(2001);
            const bool ok = info.formats.size() == 1 && f && std::string(f->name()) == expect &&
                            tqllm::gguf_tensor_bytes(2001, {64, 4}, "w") == 4 * 2 * 34;
            std::printf("PLUGIN %s: new format %s\n", ok ? "PASS" : "FAIL", info.formats.empty() ? "-" : info.formats[0].c_str());
            return ok ? 0 : 1;
        }
        // patch: the Q8_0 loader hands out the patched I8H, including routed-expert dedup delegation
        const auto * i8h = tqllm::weight_format(1000);
        std::vector<char> raw(size_t(4) * 34, 1);  // 4 x 32: no tuning launch, so the upload can stay on the host
        tqllm::Upload up = [](const void * h, size_t) { return h; };
        const tqllm::Mat m = tqllm::weight_format(8)->load(raw, 4, 32, up, nullptr);
        const bool dedup_ok = test_patched_expert_dedup(i8h);
        const bool ok = info.patches.size() == 1 && info.patches[0].find(expect) != std::string::npos &&
                        m.fmt == i8h && i8h != builtin_i8h && dedup_ok;
        std::printf("PLUGIN %s: patch %s, Q8_0 runs on %s (expert dedup %s)\n", ok ? "PASS" : "FAIL",
                    info.patches.empty() ? "-" : info.patches[0].c_str(),
                    m.fmt == i8h ? "the patched I8H" : "another format", dedup_ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        const bool ok = mode == "refuse" && std::strstr(e.what(), expect.c_str());
        std::printf("PLUGIN %s: load refused: %s\n", ok ? "PASS" : "FAIL", e.what());
        return ok ? 0 : 1;
    }
}
