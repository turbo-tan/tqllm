#include "quant_kernels.cuh"
#include "device_caps.hpp"
#include "weight_format.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

template <class T> T * dev(const std::vector<T> & h) {
    T * p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <class T> std::vector<T> host(const T * p, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

}  // namespace

void run_nc_exp_mt_tests(int & failures) {
    if (!tqllm::has_mma_m16n8()) return;
    std::mt19937 g(1337);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> byte(0, 255);
    const int E = 2, topk = 4;
    struct ShapeSpec { uint32_t gguf_type; int bpe_num; int bpe_den; int rows; int cols; const char * tag; };
    const ShapeSpec specs[] = {
        {18u, 98, 256, 64, 768, "iq3xxs_w1"},
        {18u, 98, 256, 64, 4096, "iq3xxs_w2"},
        {10u, 84, 256, 64, 768, "q2k_w1"},
        {10u, 84, 256, 64, 4096, "q2k_w2"},
    };
    for (const auto & sp : specs) {
        const auto * wf = tqllm::expert_weight_format(sp.gguf_type);
        if (!wf || !wf->has_load_into()) continue;
        const size_t raw_e = size_t(sp.rows) * size_t(sp.cols / sp.bpe_den) * size_t(sp.bpe_num);
        std::vector<char> raw(size_t(E) * raw_e);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = char(byte(g));
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < sp.rows; ++r) {
                for (int b = 0; b < sp.cols / sp.bpe_den; ++b) {
                    char * blk = raw.data() + size_t(e) * raw_e + (size_t(r) * (sp.cols / sp.bpe_den) + b) * sp.bpe_num;
                    const __half hd = __float2half(0.001f * (1 + byte(g) % 16));
                    if (sp.gguf_type == 18u) std::memcpy(blk, &hd, 2);
                    else { std::memcpy(blk + 80, &hd, 2); std::memcpy(blk + 82, &hd, 2); }
                }
            }
        }
        const size_t st = wf->row_bytes(sp.cols) * size_t(sp.rows);
        const size_t ax = wf->aux_row_bytes(sp.cols) * size_t(sp.rows);
        std::vector<char> h_w(size_t(E) * st), h_a(size_t(E) * ax);
        tqllm::Mat m{};
        for (int e = 0; e < E; ++e) {
            if (!wf->load_into(raw.data() + size_t(e) * raw_e, raw_e, sp.rows, sp.cols,
                               h_w.data() + size_t(e) * st, st, h_a.data() + size_t(e) * ax, ax, m))
                ++failures;
        }
        auto * dw = dev(h_w);
        auto * da = dev(h_a);
        m.p = dw;
        m.aux = da;
        const std::vector<int> ids_h = {0, 1, 0, 1};
        int * dids = dev(ids_h);
        for (bool pe : {false, true}) {
            std::vector<__half> xh(size_t(pe ? topk : 1) * sp.cols);
            for (auto & v : xh) v = __float2half(nd(g));
            auto * dx = dev(xh);
            __nv_bfloat16 * dy0 = nullptr, * dy1 = nullptr;
            cudaMalloc(&dy0, size_t(topk) * sp.rows * sizeof(__nv_bfloat16));
            cudaMalloc(&dy1, size_t(topk) * sp.rows * sizeof(__nv_bfloat16));
            tqllm_cuda::set_nc_exp_mt_mode(0);
            m.fmt->expert_matvec(m, dx, dy0, sp.rows, dids, 1, topk, pe, nullptr);
            const auto ref_b = host(reinterpret_cast<const uint16_t *>(dy0), size_t(topk) * sp.rows);
            for (int mode : {1, 2, 3, 4}) {
                tqllm_cuda::set_nc_exp_mt_mode(mode);
                m.fmt->expert_matvec(m, dx, dy1, sp.rows, dids, 1, topk, pe, nullptr);
                const auto got_b = host(reinterpret_cast<const uint16_t *>(dy1), size_t(topk) * sp.rows);
                if (got_b != ref_b) {
                    std::printf("FAIL %s pe=%d nc_exp_mt=%d mismatch vs mode 0\n", sp.tag, int(pe), mode);
                    ++failures;
                }
            }
            cudaFree(dx);
            cudaFree(dy0);
            cudaFree(dy1);
        }
        cudaFree(dids);
        cudaFree(dw);
        cudaFree(da);
    }
    tqllm_cuda::set_nc_exp_mt_mode(0);
    std::printf("ok   nc_exp_mt IQ3_XXS/Q2_K modes 1..4 bitwise parity\n");
}
