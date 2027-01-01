#pragma once

#include "dequant.hpp"
#include "device_caps.hpp"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace mxfp4_expert_opt_test {

inline void ck(cudaError_t st) {
    if (st != cudaSuccess) throw std::runtime_error(cudaGetErrorString(st));
}

struct Buf {
    void * p = nullptr;
    size_t bytes = 0;
    Buf() = default;
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;
    ~Buf() { if (p) cudaFree(p); }
    template <class T>
    T * alloc(size_t n) {
        if (p) { cudaFree(p); p = nullptr; }
        bytes = n * sizeof(T);
        ck(cudaMalloc(&p, std::max<size_t>(bytes, 16u)));
        return static_cast<T *>(p);
    }
    template <class T>
    T * alloc_poisoned(size_t n, uint8_t byte = 0x5Au) {
        T * dst = alloc<T>(n);
        if (bytes > 0) ck(cudaMemset(dst, int(byte), bytes));
        return dst;
    }
    template <class T>
    T * upload(const std::vector<T> & v) {
        T * dst = alloc<T>(v.size());
        if (!v.empty()) ck(cudaMemcpy(dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return dst;
    }
    template <class T>
    std::vector<T> download(size_t n) const {
        std::vector<T> out(n);
        if (n > 0) ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

struct DevPool {
    std::vector<void *> ptrs;
    DevPool() = default;
    DevPool(const DevPool &) = delete;
    DevPool & operator=(const DevPool &) = delete;
    ~DevPool() { for (void * p : ptrs) cudaFree(p); }
    const void * upload(const void * src, size_t bytes) {
        void * p = nullptr;
        ck(cudaMalloc(&p, bytes));
        ptrs.push_back(p);
        ck(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
        return p;
    }
};

inline float bf16_bits_to_f32(uint16_t bits) {
    __nv_bfloat16 b;
    std::memcpy(&b, &bits, sizeof(b));
    return __bfloat162float(b);
}

inline uint16_t f32_to_bf16_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

inline void check_bf16_close(uint16_t bits, double ref_v, float rel_tol, const char * msg) {
    const float gf = bf16_bits_to_f32(bits);
    const float rf = __bfloat162float(__float2bfloat16(float(ref_v)));
    const float tol = std::max(1e-3f, std::fabs(rf) * rel_tol);
    if (!std::isfinite(gf) || std::fabs(gf - rf) > tol) throw std::runtime_error(msg);
}

inline void run_mxfp4_expert_opt_tests(std::mt19937 & rng) {
    if (!tqllm::has_mma_m16n8()) return;
    const auto * fmt = tqllm::weight_format(tqllm::GGML_MXFP4);
    if (!fmt) throw std::runtime_error("mxfp4_expert_opt: MXFP4 format missing");

    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> exp_d(122, 127);

    // 1. Cross-kW (kW=8, 16, 32) x partial row-tile tails (rows=1, 3, 5, 37, 131) x all nc in 1..8
    //    plus nc=9 (clamped to 8), nc=0, nc<0 (valid e), e=-1 skip, grid-stride > kDedupGridGroups,
    //    and explicit NaN-row / sentinel-row wiring on every masked or skipped dmap slot.
    struct Shape { int rows; int cols; bool full_stride; };
    const Shape shapes[] = {
        {1,   256,  false},  // kW=8,  r_act=1, inactive subwarps
        {3,   1536, false},  // kW=16, r_act=3, partial 4-row tile
        {5,   2304, false},  // kW=32, r_act=1 on second tile
        {37,  1536, true},   // kW=16, partial tail + grid-stride groups > kDedupGridGroups
        {131, 2304, false},  // kW=32, multi-CTA + partial tail
    };

    for (const auto & sh : shapes) {
        const int E = 6, rows = sh.rows, cols = sh.cols, total_rows = E * rows;
        const size_t raw_bytes = size_t(total_rows) * size_t(cols / 32) * 17u;
        auto make_raw = [&]() {
            std::vector<char> raw(raw_bytes);
            for (size_t b = 0; b < raw_bytes / 17u; ++b) {
                raw[b * 17u] = char(uint8_t(exp_d(rng)));
                for (size_t j = 1; j < 17u; ++j) raw[b * 17u + j] = char(uint8_t(byte_d(rng)));
            }
            return raw;
        };
        const auto raw_a = make_raw();
        const auto raw_b = make_raw();
        std::vector<float> ref_wa(size_t(total_rows) * cols), ref_wb(size_t(total_rows) * cols);
        tqllm::dequantize_host_rows(tqllm::GGML_MXFP4, raw_a.data(), raw_a.size(), ref_wa.data(), total_rows, cols);
        tqllm::dequantize_host_rows(tqllm::GGML_MXFP4, raw_b.data(), raw_b.size(), ref_wb.data(), total_rows, cols);

        DevPool pool;
        auto upload_fn = [&](const void * src, size_t bytes) { return pool.upload(src, bytes); };
        const tqllm::Mat ma = fmt->load(raw_a, total_rows, cols, upload_fn, nullptr);
        const tqllm::Mat mb = fmt->load(raw_b, total_rows, cols, upload_fn, nullptr);

        // mode > 0: nc=mode (9 clamps to 8); mode == 0 or -2: valid expert skipped (nc<=0); mode == -1: e=-1 skipped.
        std::vector<int> group_nc = {1, 2, 3, 4, 5, 6, 7, 8, 9, 0, -2, -1};
        if (sh.full_stride) {
            while (int(group_nc.size()) < tqllm_cuda::kDedupGridGroups + 7) {
                group_nc.push_back(1 + (int(group_nc.size()) % 8));
            }
        }
        const int n_groups = int(group_nc.size());
        std::vector<int> h_dmap(size_t(n_groups) * tqllm_cuda::kDedupStride, -1);
        std::vector<int> h_ids;
        std::vector<int> width_samples;  // at least one assignment index from each width 1..8 and clamped 9
        for (int g = 0; g < n_groups; ++g) {
            int * rec = h_dmap.data() + size_t(g) * tqllm_cuda::kDedupStride;
            const int mode = group_nc[size_t(g)];
            if (mode == -1) {
                rec[0] = -1;
                rec[1] = 2;
                continue;
            }
            const int e = g % (E - 1);  // leave expert E-1 as an unreferenced guard bank
            rec[0] = e;
            rec[1] = mode;
            const int eff = std::max(0, std::min(mode, tqllm_cuda::kDedupCols));
            if (g < 9 && eff > 0) width_samples.push_back(int(h_ids.size()));
            for (int c = 0; c < eff; ++c) {
                const int slot = int(h_ids.size());
                rec[2 + c] = slot;
                rec[2 + tqllm_cuda::kDedupCols + c] = slot;
                h_ids.push_back(e);
            }
        }
        const int n_x = int(h_ids.size());
        const int sentinel_out = n_x;
        const int nan_x_row = n_x;
        // Wire nan_x_row and sentinel_out into every inactive/skipped dmap slot so any unguarded read/write trips.
        for (int g = 0; g < n_groups; ++g) {
            int * rec = h_dmap.data() + size_t(g) * tqllm_cuda::kDedupStride;
            const int mode = group_nc[size_t(g)];
            const int eff = (mode > 0) ? std::min(mode, tqllm_cuda::kDedupCols) : 0;
            for (int c = eff; c < tqllm_cuda::kDedupCols; ++c) {
                rec[2 + c] = nan_x_row;
                rec[2 + tqllm_cuda::kDedupCols + c] = sentinel_out;
            }
        }

        std::vector<__half> hx(size_t(n_x + 1) * cols);
        for (int i = 0; i < n_x * cols; ++i) hx[size_t(i)] = __float2half(xdist(rng));
        std::fill_n(hx.data() + size_t(nan_x_row) * cols, cols, __float2half(std::numeric_limits<float>::quiet_NaN()));

        Buf dx, ddmap, dids, dya_mv, dyb_mv, dya_d, dyb_d, dya_d2, dyb_d2;
        auto * px = dx.upload(hx);
        auto * pdmap = ddmap.upload(h_dmap);
        auto * pids = dids.upload(h_ids);
        const size_t act_el = size_t(n_x) * rows;
        const size_t out_el = size_t(n_x + 1) * rows;
        auto * pya_mv = dya_mv.alloc_poisoned<__nv_bfloat16>(act_el);
        auto * pyb_mv = dyb_mv.alloc_poisoned<__nv_bfloat16>(act_el);
        auto * pya_d  = dya_d.alloc_poisoned<__nv_bfloat16>(out_el);
        auto * pyb_d  = dyb_d.alloc_poisoned<__nv_bfloat16>(out_el);
        auto * pya_d2 = dya_d2.alloc_poisoned<__nv_bfloat16>(out_el);
        auto * pyb_d2 = dyb_d2.alloc_poisoned<__nv_bfloat16>(out_el);

        tqllm_cuda::mxfp4_expert_matvec(ma.p, ma.aux, px, pya_mv, rows, cols, pids, n_x, 1, true, nullptr);
        tqllm_cuda::mxfp4_expert_matvec(mb.p, mb.aux, px, pyb_mv, rows, cols, pids, n_x, 1, true, nullptr);
        tqllm_cuda::mxfp4_expert_matvec_dedup(ma.p, ma.aux, px, pya_d, rows, cols, pdmap, n_groups, nullptr);
        tqllm_cuda::mxfp4_expert_matvec_dedup(mb.p, mb.aux, px, pyb_d, rows, cols, pdmap, n_groups, nullptr);
        tqllm_cuda::mxfp4_expert_matvec_dedup2(ma.p, ma.aux, mb.p, mb.aux, px, pya_d2, pyb_d2, rows, cols, pdmap, n_groups, nullptr);
        ck(cudaDeviceSynchronize());

        const auto ya_mv = dya_mv.download<uint16_t>(act_el);
        const auto yb_mv = dyb_mv.download<uint16_t>(act_el);
        const auto ya_d  = dya_d.download<uint16_t>(out_el);
        const auto yb_d  = dyb_d.download<uint16_t>(out_el);
        const auto ya_d2 = dya_d2.download<uint16_t>(out_el);
        const auto yb_d2 = dyb_d2.download<uint16_t>(out_el);

        for (size_t i = 0; i < act_el; ++i) {
            if (!std::isfinite(bf16_bits_to_f32(ya_mv[i])) || !std::isfinite(bf16_bits_to_f32(yb_mv[i]))) {
                throw std::runtime_error("mxfp4_expert_opt: non-finite active output (NaN isolation failure)");
            }
            if (ya_d[i] != ya_mv[i] || ya_d2[i] != ya_mv[i] || yb_d[i] != yb_mv[i] || yb_d2[i] != yb_mv[i]) {
                throw std::runtime_error("mxfp4_expert_opt: dedup{,2} bit mismatch vs matvec (rows=" +
                                         std::to_string(rows) + ", cols=" + std::to_string(cols) + ")");
            }
        }
        for (int r = 0; r < rows; ++r) {
            const size_t idx = size_t(sentinel_out) * rows + r;
            if (ya_d[idx] != 0x5A5Au || yb_d[idx] != 0x5A5Au || ya_d2[idx] != 0x5A5Au || yb_d2[idx] != 0x5A5Au) {
                throw std::runtime_error("mxfp4_expert_opt: OOB or skipped-slot write into sentinel row");
            }
        }
        // Verify numerical accuracy vs FP64 CPU reference across one sample from every width nc=1..8 and clamped 9.
        for (int a : width_samples) {
            const int e = h_ids[size_t(a)];
            for (int r = 0; r < rows; ++r) {
                double acc_a = 0.0, acc_b = 0.0;
                const float * wra = ref_wa.data() + (size_t(e) * rows + r) * cols;
                const float * wrb = ref_wb.data() + (size_t(e) * rows + r) * cols;
                const __half * xr = hx.data() + size_t(a) * cols;
                for (int c = 0; c < cols; ++c) {
                    const double xv = double(__half2float(xr[c]));
                    acc_a += double(wra[c]) * xv;
                    acc_b += double(wrb[c]) * xv;
                }
                check_bf16_close(ya_mv[size_t(a) * rows + r], acc_a, 1.5e-2f, "mxfp4_expert_opt: FP64 ref mismatch (A)");
                check_bf16_close(yb_mv[size_t(a) * rows + r], acc_b, 1.5e-2f, "mxfp4_expert_opt: FP64 ref mismatch (B)");
            }
        }

        if (sh.rows == 1) {
            auto expect_bad_align = [](auto fn, const char * tag) {
                bool threw = false;
                try { fn(); } catch (const std::invalid_argument &) { threw = true; }
                if (!threw) throw std::runtime_error(std::string("mxfp4_expert_opt: expected alignment throw for ") + tag);
            };
            const auto * wa_bad = static_cast<const uint8_t *>(ma.p) + 1;
            const auto * wb_bad = static_cast<const uint8_t *>(mb.p) + 1;
            expect_bad_align([&]{ tqllm_cuda::mxfp4_expert_matvec(wa_bad, ma.aux, px, pya_mv, rows, cols, pids, 1, 1, true, nullptr); }, "matvec w+1");
            expect_bad_align([&]{ tqllm_cuda::mxfp4_expert_matvec(ma.p, ma.aux, px + 1, pya_mv, rows, cols, pids, 1, 1, true, nullptr); }, "matvec x+1");
            expect_bad_align([&]{ tqllm_cuda::mxfp4_expert_matvec2(ma.p, ma.aux, wb_bad, mb.aux, px, pya_mv, pyb_mv, rows, cols, pids, 1, 1, nullptr); }, "matvec2 wb+1");
            expect_bad_align([&]{ tqllm_cuda::mxfp4_expert_matvec_dedup(wa_bad, ma.aux, px, pya_d, rows, cols, pdmap, 1, nullptr); }, "dedup w+1");
            expect_bad_align([&]{ tqllm_cuda::mxfp4_expert_matvec_dedup(ma.p, ma.aux, px + 1, pya_d, rows, cols, pdmap, 1, nullptr); }, "dedup x+1");
            expect_bad_align([&]{ tqllm_cuda::mxfp4_expert_matvec_dedup2(ma.p, ma.aux, wb_bad, mb.aux, px, pya_d2, pyb_d2, rows, cols, pdmap, 1, nullptr); }, "dedup2 wb+1");
        }
    }

    // 2. Exhaustive 16-nibble E2M1, all-nib=8 (-0.0 -> +0.0 BF16), extreme E8M0 (0, 1, 128, 200),
    //    cancellation-sensitive, and active NaN/Inf bit-exact cross-check against unchanged dense mxfp4_matvec.
    {
        constexpr int rows = 5, cols = 64, nc = 7;
        std::vector<uint8_t> hw(size_t(rows) * (cols / 2)), ha(size_t(rows) * (cols / 32));
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < 16; ++j) {
                hw[size_t(r) * 32 + j] = (r == 4) ? 0x88u : uint8_t(((j & 15) << 4) | ((15 - j) & 15));
                hw[size_t(r) * 32 + 16 + j] = 0x88u;  // all nibbles == 8 (-0.0)
            }
            ha[size_t(r) * 2 + 0] = uint8_t(r == 0 ? 0 : (r == 1 ? 1 : (r == 2 ? 200 : 128)));
            ha[size_t(r) * 2 + 1] = 128;
        }
        std::vector<__half> hx(size_t(nc) * cols, __float2half(0.0f));
        for (int c = 0; c < 4; ++c) {
            for (int j = 0; j < cols; ++j) {
                hx[size_t(c) * cols + j] = __float2half((j == 0 && c == 0) ? -0.0f : (0.125f * float((j + c) % 5 - 2)));
            }
        }
        // Col 4: FMA-order-sensitive cancellation (weights {-12,-8,-6,-4}: intended pair order keeps -3*2^-13, reversed cancels to 0).
        hx[size_t(4) * cols + 0] = __float2half(1024.0f);
        hx[size_t(4) * cols + 2] = __float2half(0x1p-14f);
        hx[size_t(4) * cols + 3] = __float2half(-3072.0f);
        // Col 5: independent +Inf propagation; Col 6: independent qNaN propagation vs unpack32/dot32_unpacked.
        hx[size_t(5) * cols + 0] = __float2half(std::numeric_limits<float>::infinity());
        hx[size_t(6) * cols + 1] = __float2half(std::numeric_limits<float>::quiet_NaN());
        std::vector<int> h_ids(nc, 0);
        std::vector<int> h_dmap(tqllm_cuda::kDedupStride, -1);
        h_dmap[0] = 0;
        h_dmap[1] = nc;
        for (int c = 0; c < nc; ++c) {
            h_dmap[2 + c] = c;
            h_dmap[2 + tqllm_cuda::kDedupCols + c] = c;
        }
        Buf dw, da, dx, dids, ddmap, dy_mv, dy_dd, dy_dense;
        auto * pw = dw.upload(hw);
        auto * pa = da.upload(ha);
        auto * px = dx.upload(hx);
        auto * pids = dids.upload(h_ids);
        auto * pdmap = ddmap.upload(h_dmap);
        const size_t el = size_t(nc) * rows;
        auto * py_mv = dy_mv.alloc_poisoned<__nv_bfloat16>(el);
        auto * py_dd = dy_dd.alloc_poisoned<__nv_bfloat16>(el);
        auto * py_dn = dy_dense.alloc_poisoned<__nv_bfloat16>(el);

        tqllm_cuda::mxfp4_expert_matvec(pw, pa, px, py_mv, rows, cols, pids, nc, 1, true, nullptr);
        tqllm_cuda::mxfp4_expert_matvec_dedup(pw, pa, px, py_dd, rows, cols, pdmap, 1, nullptr);
        tqllm_cuda::mxfp4_matvec(pw, pa, px, py_dn, false, rows, cols, nc, nullptr, rows);
        ck(cudaDeviceSynchronize());

        const auto ymv = dy_mv.download<uint16_t>(el);
        const auto ydd = dy_dd.download<uint16_t>(el);
        const auto ydn = dy_dense.download<uint16_t>(el);
        if (ymv != ydd || ymv != ydn) {
            throw std::runtime_error("mxfp4_expert_opt: extreme E8M0/nibble/NaN/cancel mismatch vs dense mxfp4_matvec");
        }
        // Row 4 is all 0x88 (-0.0 weights): finite cols 0..4 must produce exact +0.0 BF16 bits (0x0000).
        for (int c = 0; c < 5; ++c) {
            if (ymv[size_t(c) * rows + 4] != 0x0000u) {
                throw std::runtime_error("mxfp4_expert_opt: all-nib8 row did not produce +0.0 BF16 bits");
            }
        }
        // Exact BF16 bit verification for all finite rows r=0..3 (E8M0=0, 1, 200, 128) on exact dyadic cols 0..3.
        static constexpr double kE2M1[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                double ref = 0.0;
                const double d = std::ldexp(1.0, int(ha[size_t(r) * 2]) - 128);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = hw[size_t(r) * 32 + j];
                    ref += kE2M1[b & 15] * double(__half2float(hx[size_t(c) * cols + j]));
                    ref += kE2M1[b >> 4] * double(__half2float(hx[size_t(c) * cols + 16 + j]));
                }
                const uint16_t exp_bits = f32_to_bf16_bits(float(ref * d));
                if (ymv[size_t(c) * rows + r] != exp_bits) {
                    throw std::runtime_error("mxfp4_expert_opt: exact BF16 mismatch for E8M0=" +
                                             std::to_string(int(ha[size_t(r) * 2])));
                }
            }
        }
    }
}

}  // namespace mxfp4_expert_opt_test
