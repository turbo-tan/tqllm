// Dense projections of a several-sequence verify block (9..32 tokens): one matvec_f32 of all columns must equal the
// launches of 8 columns that Checkpoint::project ran (bit for bit, per format), and read the weights once instead of once
// per 8 columns. Prints every registered format; fails only on a format that claims wide exact columns
// (max_exact_cols() > 8) and differs.
#include "formats/weight/weight_format.hpp"
#include "core/fitq_mat.hpp"
#include "core/gguf.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
using namespace tqllm;
static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }

static std::vector<char> make_raw(uint32_t type, int rows, int cols, std::mt19937 & rng) {
    if (type >= GGML_FITQ_T2 && type <= GGML_FITQ_PLAIN8) {
        const uint8_t code = uint8_t(type - GGML_FITQ_T2);
        const bool plain8 = code == kFitqCodePlain8;
        FitqMat hdr{};
        hdr.code = code;
        hdr.rot_in_log2 = 9;  // 512 divides cols = 2560
        hdr.rot_out_log2 = rows >= 65536 ? 0 : 7;  // LM heads are unrotated output; dense layers use 128
        hdr.flags = uint8_t(2 + (hdr.rot_out_log2 != 0));
        hdr.rows = uint32_t(rows);
        hdr.cols = uint32_t(cols);
        hdr.sign_bytes = uint32_t((cols + 31) / 32 * 4);
        hdr.row_scale_bytes = uint32_t(rows * 2);
        hdr.out_sign_bytes = hdr.rot_out_log2 ? uint32_t((rows + 31) / 32 * 4) : 0;
        hdr.stream_bytes = uint32_t(gguf_tensor_bytes(type, {uint64_t(cols), uint64_t(rows)}, "w"));
        hdr.slot_bytes = 0;
        hdr.unit = plain8 ? 1.f : 0.125f;
        hdr.centre = fitq_code_centre(code);
        const size_t total = size_t(fitq_stream_offset(hdr, false) + hdr.stream_bytes);
        std::vector<char> raw(total);
        std::memcpy(raw.data(), &hdr, sizeof hdr);
        std::uniform_int_distribution<int> bd(0, 0x3B);
        for (size_t i = sizeof hdr; i < total; ++i) raw[i] = char(bd(rng));
        const size_t scale_off = sizeof hdr + hdr.sign_bytes;
        const __half sc = __float2half_rn(0.01f);
        for (int r = 0; r < rows; ++r) std::memcpy(raw.data() + scale_off + size_t(r) * 2, &sc, 2);
        return raw;
    }
    std::vector<char> raw(gguf_tensor_bytes(type, {uint64_t(cols), uint64_t(rows)}, "w"));
    std::uniform_int_distribution<int> bd(0, 0x3B);
    for (auto & c : raw) c = char(bd(rng));
    return raw;
}

int main() {
    // rows: a dense projection, and an LM-head height (>= 65536 rows: the 9..16-column kernels pick another split there)
    int fails = 0;
    std::vector<uint32_t> types;
    for (uint32_t type = 0; type < 64; ++type) types.push_back(type);
    for (uint32_t type = GGML_FITQ_T2; type <= GGML_FITQ_PLAIN8; ++type) types.push_back(type);
    for (const int rows : {2048, 81920}) {
    constexpr int cols = 2560, maxn = 32;
    std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> xh(size_t(cols) * maxn);
    std::vector<float> xf(size_t(cols) * maxn);
    for (size_t i = 0; i < xh.size(); ++i) { xf[i] = nd(rng); xh[i] = __float2half(xf[i]); }
    __half * dx; float * dxf, * y1, * y2;
    check(cudaMalloc(&dx, xh.size() * 2)); check(cudaMalloc(&dxf, xf.size() * 4));
    check(cudaMalloc(&y1, size_t(rows) * maxn * 4)); check(cudaMalloc(&y2, size_t(rows) * maxn * 4));
    check(cudaMemcpy(dx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dxf, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t a, b; check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
    for (const uint32_t type : types) {
        const auto * f = weight_format(type);
        if (!f || f->basis() != Basis::Plain) continue;
        std::vector<void *> keep; Mat m;
        try {
            const auto raw = make_raw(type, rows, cols, rng);
            Upload up = [&](const void * h, size_t n) { void * p; check(cudaMalloc(&p, n)); check(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice)); keep.push_back(p); return (const void *) p; };
            m = f->load(raw, rows, cols, up, nullptr);
        } catch (const std::exception & e) { for (void * p : keep) cudaFree(p); continue; }
        const bool a8 = m.fmt->has_a8();
        try {  // a format without a kernel on this GPU (sm < 80: the MMA-only formats) says so on its first launch
            if (a8) m.fmt->project_a8(m, dxf, y2, A8OutMode::F32, 1, nullptr);
            else m.fmt->matvec_f32(m, dx, y2, 1, nullptr);
            check(cudaDeviceSynchronize());
        } catch (const std::exception & e) {
            cudaGetLastError();
            std::printf("%-11s type %3u rows %6d: no matvec on this GPU (%s)\n", f->name(), type, rows, e.what());
            for (void * p : keep) cudaFree(p);
            continue;
        }
        const int step = m.fmt->max_matvec_cols(), claim = m.fmt->max_exact_cols();
        auto run_one = [&](int n, float * y) {
            if (a8) m.fmt->project_a8(m, dxf, y, A8OutMode::F32, n, nullptr);
            else m.fmt->matvec_f32(m, dx, y, n, nullptr);
        };
        auto per_step = [&](int n) {
            for (int b0 = 0; b0 < n; b0 += step) {
                const int cnt = std::min(step, n - b0);
                if (a8) m.fmt->project_a8(m, dxf + size_t(b0) * cols, y2 + size_t(b0) * rows, A8OutMode::F32, cnt, nullptr);
                else m.fmt->matvec_f32(m, dx + size_t(b0) * cols, y2 + size_t(b0) * rows, cnt, nullptr);
            }
        };
        std::printf("%-11s type %3u rows %6d step %2d claims %2d:", f->name(), type, rows, step, claim);
        bool all_same = true;
        for (int n : {12, 16, 24, 32}) {
            bool same = false;
            try {
                check(cudaMemset(y1, 0, size_t(rows) * maxn * 4)); check(cudaMemset(y2, 0, size_t(rows) * maxn * 4));
                run_one(n, y1); per_step(n); check(cudaDeviceSynchronize());
                std::vector<float> r1(size_t(rows) * n), r2(r1.size());
                check(cudaMemcpy(r1.data(), y1, r1.size() * 4, cudaMemcpyDeviceToHost)); check(cudaMemcpy(r2.data(), y2, r2.size() * 4, cudaMemcpyDeviceToHost));
                same = std::memcmp(r1.data(), r2.data(), r1.size() * 4) == 0;
            } catch (const std::exception &) { cudaGetLastError(); }
            std::printf(" %d:%s", n, same ? "same" : "DIFF");
            if (n <= claim) all_same &= same;
            if (n == 24 && same) {
                float t1 = 0, t2 = 0; constexpr int reps = 30;
                for (int k = 0; k < 3; ++k) { run_one(n, y1); per_step(n); }
                check(cudaEventRecord(a)); for (int k = 0; k < reps; ++k) run_one(n, y1); check(cudaEventRecord(b)); check(cudaEventSynchronize(b)); check(cudaEventElapsedTime(&t1, a, b));
                check(cudaEventRecord(a)); for (int k = 0; k < reps; ++k) per_step(n); check(cudaEventRecord(b)); check(cudaEventSynchronize(b)); check(cudaEventElapsedTime(&t2, a, b));
                std::printf(" (24 cols: one launch %.1f us, per %d %.1f us)", 1e3f * t1 / reps, step, 1e3f * t2 / reps);
            }
        }
        std::printf("%s\n", claim > step && !all_same ? "  FAIL" : "");
        fails += claim > step && !all_same;
        for (void * p : keep) cudaFree(p);
    }
    cudaFree(dx); cudaFree(dxf); cudaFree(y1); cudaFree(y2);
    }
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
