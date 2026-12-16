// Q5_0 (GGUF 6) and Q5_1 (GGUF 7) loaders -> native U5H (u4h FMT 19):
// verifies bit-exact FP16 dequant, dense matvec_f32 & gemm, and stacked expert_matvec & grouped expert_gemm.
#include "device_caps.hpp"
#include "experts/moe_kernels.cuh"
#include "formats/weight/dequant.hpp"
#include "formats/weight/quant_kernels.cuh"
#include "formats/weight/weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }

static bool test_type(uint32_t gguf_type, const char * label, int rows, int cols, int n_exp, int n_tok, int topk, std::mt19937 & rng) {
    const int bsz = (gguf_type == 6) ? 22 : 24;
    const int nb = cols / 32;
    const int tot_rows = rows * n_exp;
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<char> raw(size_t(tot_rows) * nb * bsz);
    for (size_t b = 0; b < size_t(tot_rows) * nb; ++b) {
        char * blk = raw.data() + b * bsz;
        const __half d = __float2half(0.002f * (1.f + std::fabs(nd(rng))));
        std::memcpy(blk, &d, 2);
        int off = 2;
        if (gguf_type == 7) {
            const __half m = __float2half(0.005f * nd(rng));
            std::memcpy(blk + 2, &m, 2);
            off = 4;
        }
        for (int i = off; i < bsz; ++i) blk[i] = char(byte(rng));
    }
    const auto * fmt = tqllm::weight_format(gguf_type);
    if (!fmt) { std::printf("FAIL: no %s format (GGUF type %u)\n", label, gguf_type); return false; }

    std::vector<float> w(size_t(tot_rows) * cols);
    tqllm::dequantize_host(gguf_type, raw.data(), w.data(), int64_t(w.size()));

    std::vector<void *> keep;
    tqllm::Upload up = [&](const void * h, size_t bytes) {
        void * p;
        check(cudaMalloc(&p, bytes));
        check(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice));
        keep.push_back(p);
        return static_cast<const void *>(p);
    };
    const tqllm::Mat m = fmt->load(raw, tot_rows, cols, up, nullptr);

    // 1. Bit-exact FP16 dequant check
    __half * dw = nullptr;
    check(cudaMalloc(&dw, w.size() * 2));
    m.fmt->dequant_h(m, dw, nullptr);
    std::vector<__half> got_dq(w.size());
    check(cudaMemcpy(got_dq.data(), dw, got_dq.size() * 2, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        const __half e = __float2half(w[i]);
        if (std::memcmp(&e, &got_dq[i], 2)) ++bad;
    }

    // 2. Dense matvec_f32 (n = 3)
    const int n_mv = 3;
    std::vector<__half> x(size_t(n_tok) * cols);
    for (auto & v : x) v = __float2half(0.25f * nd(rng));
    __half * dx = nullptr;
    float * dy = nullptr;
    check(cudaMalloc(&dx, x.size() * 2));
    check(cudaMalloc(&dy, size_t(n_mv) * tot_rows * 4));
    check(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    m.fmt->matvec_f32(m, dx, dy, n_mv, nullptr);
    check(cudaDeviceSynchronize());
    std::vector<float> y_mv(size_t(n_mv) * tot_rows);
    check(cudaMemcpy(y_mv.data(), dy, y_mv.size() * 4, cudaMemcpyDeviceToHost));

    double worst_mv_abs = 0.0;
    for (int t = 0; t < n_mv; ++t) {
        for (int r = 0; r < tot_rows; ++r) {
            double s = 0.0;
            for (int c = 0; c < cols; ++c) s += double(w[size_t(r) * cols + c]) * __half2float(x[size_t(t) * cols + c]);
            worst_mv_abs = std::max(worst_mv_abs, std::fabs(y_mv[size_t(t) * tot_rows + r] - s));
        }
    }

    // 3. Stacked expert_matvec and grouped expert_gemm
    double worst_emv_abs = 0.0;
    double worst_egemm_abs = 0.0;
    if (m.fmt->has_expert_matvec()) {
        std::vector<int> h_ids(size_t(n_tok) * topk);
        for (int t = 0; t < n_tok; ++t) {
            for (int k = 0; k < topk; ++k) h_ids[size_t(t) * topk + k] = (t + k) % n_exp;
        }
        int * d_ids = nullptr, * d_counts = nullptr, * d_groups = nullptr;
        __nv_bfloat16 * d_y_emv = nullptr, * d_y_eg = nullptr;
        check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
        check(cudaMalloc(&d_counts, size_t(n_exp) * sizeof(int)));
        check(cudaMalloc(&d_groups, size_t(n_exp) * n_tok * sizeof(int)));
        check(cudaMalloc(&d_y_emv, size_t(n_tok) * topk * rows * sizeof(__nv_bfloat16)));
        check(cudaMalloc(&d_y_eg, size_t(n_tok) * topk * rows * sizeof(__nv_bfloat16)));
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));

        m.fmt->expert_matvec(m, dx, d_y_emv, rows, d_ids, n_tok, topk, false, nullptr);
        tqllm_cuda::moe_group(d_ids, d_counts, d_groups, n_exp, n_tok, topk, nullptr);
        const bool g_ok = m.fmt->expert_gemm(m, dx, d_y_eg, rows, d_counts, d_groups, n_tok, n_exp, topk, false, nullptr);
        check(cudaDeviceSynchronize());
        if (!g_ok) {
            std::printf("FAIL %s: expert_gemm returned false for cols=%d\n", label, cols);
            return false;
        }

        std::vector<__nv_bfloat16> y_emv(size_t(n_tok) * topk * rows), y_eg(size_t(n_tok) * topk * rows);
        check(cudaMemcpy(y_emv.data(), d_y_emv, y_emv.size() * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y_eg.data(), d_y_eg, y_eg.size() * 2, cudaMemcpyDeviceToHost));

        for (int t = 0; t < n_tok; ++t) {
            for (int k = 0; k < topk; ++k) {
                const int e = h_ids[size_t(t) * topk + k];
                for (int r = 0; r < rows; ++r) {
                    double s = 0.0;
                    const size_t wrow = size_t(e * rows + r) * cols;
                    for (int c = 0; c < cols; ++c) s += double(w[wrow + c]) * __half2float(x[size_t(t) * cols + c]);
                    const size_t oi = (size_t(t) * topk + k) * rows + r;
                    worst_emv_abs = std::max(worst_emv_abs, std::fabs(__bfloat162float(y_emv[oi]) - s));
                    worst_egemm_abs = std::max(worst_egemm_abs, std::fabs(__bfloat162float(y_eg[oi]) - s));
                }
            }
        }
        // Also test tiled expert bank path on sm_80+ when cols % 128 == 0
        if (tqllm::has_mma_m16n8() && (cols % 128) == 0 && (rows % 16) == 0) {
            tqllm_cuda::tile_expert_rows_device(static_cast<char *>(const_cast<void *>(m.p)), n_exp, rows, cols, 16, nullptr);
            tqllm_cuda::set_tiled_experts(true);
            __nv_bfloat16 * d_y_emv_t = nullptr, * d_y_eg_t = nullptr;
            check(cudaMalloc(&d_y_emv_t, size_t(n_tok) * topk * rows * sizeof(__nv_bfloat16)));
            check(cudaMalloc(&d_y_eg_t, size_t(n_tok) * topk * rows * sizeof(__nv_bfloat16)));
            m.fmt->expert_matvec(m, dx, d_y_emv_t, rows, d_ids, n_tok, topk, false, nullptr);
            m.fmt->expert_gemm(m, dx, d_y_eg_t, rows, d_counts, d_groups, n_tok, n_exp, topk, false, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> y_emv_t(y_emv.size()), y_eg_t(y_eg.size());
            check(cudaMemcpy(y_emv_t.data(), d_y_emv_t, y_emv_t.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(y_eg_t.data(), d_y_eg_t, y_eg_t.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < y_emv.size(); ++i) {
                if (std::memcmp(&y_emv[i], &y_emv_t[i], 2)) worst_emv_abs = 1.0;
                if (std::memcmp(&y_eg[i], &y_eg_t[i], 2)) worst_egemm_abs = 1.0;
            }
            tqllm_cuda::set_tiled_experts(false);
            cudaFree(d_y_emv_t);
            cudaFree(d_y_eg_t);
        }
        cudaFree(d_ids); cudaFree(d_counts); cudaFree(d_groups); cudaFree(d_y_emv); cudaFree(d_y_eg);
    }

    // 4. DenseTiled (U5HT / U5ST) bit-exact equivalence check on sm_80+ when cols % 128 == 0
    if (tqllm::has_mma_m16n8() && (cols % 128) == 0 && (tot_rows % 16) == 0) {
        tqllm::Mat mt = fmt->load(raw, tot_rows, cols, up, nullptr);
        if (!tqllm::tile_dense(mt)) {
            std::printf("FAIL %s: tile_dense returned false for %dx%d\n", label, tot_rows, cols);
            return false;
        }
        check(cudaMemset(dw, 0, w.size() * 2));
        mt.fmt->dequant_h(mt, dw, nullptr);
        std::vector<__half> got_tdq(w.size());
        check(cudaMemcpy(got_tdq.data(), dw, got_tdq.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < w.size(); ++i) {
            if (std::memcmp(&got_dq[i], &got_tdq[i], 2)) ++bad;
        }
        check(cudaMemset(dy, 0, size_t(n_mv) * tot_rows * 4));
        mt.fmt->matvec_f32(mt, dx, dy, n_mv, nullptr);
        check(cudaDeviceSynchronize());
        std::vector<float> y_tmv(y_mv.size());
        check(cudaMemcpy(y_tmv.data(), dy, y_tmv.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < y_mv.size(); ++i) {
            worst_mv_abs = std::max(worst_mv_abs, double(std::fabs(y_mv[i] - y_tmv[i])));
        }
    }

    const bool ok = (bad == 0) && (worst_mv_abs < 1e-3) && (worst_emv_abs < 2e-2) && (worst_egemm_abs < 2e-2);
    std::printf("%s -> %s (cols=%d): dq_bad=%zu/%zu, mv_f32_abs=%.2e, emv_bf16_abs=%.2e, egemm_bf16_abs=%.2e: %s\n",
                label, m.fmt->name(), cols, bad, w.size(), worst_mv_abs, worst_emv_abs, worst_egemm_abs, ok ? "PASS" : "FAIL");
    for (void * p : keep) cudaFree(p);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    return ok;
}

int main() {
    std::mt19937 rng(11);
    bool ok = true;
    ok = ok && test_type(6, "Q5_0", 32, 2688, 4, 20, 2, rng);  // Nemotron-3-Nano ffn_up_exps cols
    ok = ok && test_type(6, "Q5_0", 32, 1856, 4, 20, 2, rng);  // non-128-multiple cols (% 64 == 0)
    ok = ok && test_type(7, "Q5_1", 32, 2688, 4, 20, 2, rng);  // Nemotron-3-Nano ffn_up_shexp Q5_1
    ok = ok && test_type(7, "Q5_1", 32, 1856, 4, 20, 2, rng);
    return ok ? 0 : 1;
}
