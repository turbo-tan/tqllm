// G2: X3 weight format. For each codec table row: dequant() then a host GEMV of the dequantised
// matrix must match gemv() (dequant + host GEMV < 2e-3 RMS); the codec seam is proven by running
// the test-only scalar codec through the same reconstruct/gemv skeletons. sq (n=1) and x3v (n=2..8)
// are both exercised. The straight-to-int8 reconstruct must equal the engine's own quantise kernel
// (int8_quant_rows on dequant_rows' output) bit for bit. The window GEMV (the serving default) runs
// every row that has one: column bit-identity for n = 1..16 and the same host GEMV reference. Its f32-output form
// (the engine's matvec_f32) returns exactly those bf16 values widened, at the codec seam and through the registry.
// No llama-paw needed here (that bit-match lives in the porting notes).
#include "int8_gemm.cuh"
#include "debug.hpp"
#include "device_caps.hpp"
#include "window.hpp"
#include "x3.cuh"
#include "weight_format.hpp"
#include "x3_record.hpp"
#include "gguf.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

uint32_t g_state = 12345u;
uint32_t lcg() { g_state = g_state * 1664525u + 1013904223u; return g_state; }
float rnd() { return (float(int32_t(lcg() >> 8)) / float(1 << 23)) * 0.25f; }  // ~[-0.25, 0.25]

bool g_ok = true;
void check(bool c, const std::string& what) {
    if (!c) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); g_ok = false; }
}

template <typename T>
T* dev_up(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess) { std::fprintf(stderr, "cudaMalloc failed\n"); std::exit(2); }
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

template <typename T>
std::vector<T> down(T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

void col_identity(const x3::X3Codec* c, int rows, int cols) {
    const int tiles = (rows / 16) * (cols / 16);
    std::vector<uint16_t> trellis(size_t(tiles) * c->words);
    for (auto& v : trellis) v = uint16_t(lcg() >> 13);
    std::vector<half> suh(cols, __float2half(1.f)), svh(rows, __float2half(1.f));
    uint16_t* d_t = dev_up(trellis); half* d_suh = dev_up(suh); half* d_svh = dev_up(svh);
    const int nmax = 8;
    std::vector<half> x(size_t(cols) * nmax);
    for (auto& v : x) v = __float2half(rnd());
    auto run = [&](int n) {
        std::vector<float> A(size_t(n) * cols);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < cols; ++i) A[size_t(j) * cols + i] = __half2float(x[size_t(i) * nmax + j]);
        float* dA = dev_up(A); float* dC = nullptr; cudaMalloc(&dC, size_t(n) * rows * 4);
        half* dH = nullptr; cudaMalloc(&dH, size_t(n) * cols * 2);
        std::vector<float> C(size_t(n) * rows);
        c->gemv(dA, d_t, dC, n, cols, rows, d_suh, dH, d_svh, nullptr, 0);
        cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(dA); cudaFree(dC); cudaFree(dH);
        return C;
    };
    const std::vector<float> C8 = run(nmax);
    bool eq = true;
    for (int n = 1; n < nmax && eq; ++n) {
        const std::vector<float> Cn = run(n);
        for (int j = 0; j < n && eq; ++j)
            for (int r = 0; r < rows && eq; ++r)
                if (Cn[size_t(j) * rows + r] != C8[size_t(j) * rows + r]) eq = false;
    }
    check(eq, std::string(c->name) + ": column bit-identical n=1..8 (rows=" + std::to_string(rows) + " cols=" + std::to_string(cols) + ")");
    cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh);
}

// dequant_rows (out-major, row stride ld) must hold exactly dequant's values transposed: W_rows[r*ld + c] ==
// W[c*rows + r], bit for bit, and must not touch the ld padding.
void rows_identity(const x3::X3Codec* c, int rows, int cols, int ld) {
    std::vector<uint16_t> trellis(size_t(rows / 16) * (cols / 16) * c->words);
    for (auto& v : trellis) v = uint16_t(lcg() >> 13);
    std::vector<half> suh(cols), svh(rows);
    for (auto& v : suh) v = __float2half(0.5f + rnd());
    for (auto& v : svh) v = __float2half(0.5f + rnd());
    uint16_t* d_t = dev_up(trellis);
    half* d_suh = dev_up(suh);
    half* d_svh = dev_up(svh);
    half *d_W = nullptr, *d_R = nullptr;
    cudaMalloc(&d_W, size_t(rows) * cols * sizeof(half));
    cudaMalloc(&d_R, size_t(rows) * ld * sizeof(half));
    cudaMemset(d_R, 0x7b, size_t(rows) * ld * sizeof(half));   // padding sentinel
    c->dequant(d_W, d_t, d_suh, d_svh, rows, cols, 0);
    c->dequant_rows(d_R, ld, d_t, d_suh, d_svh, rows, cols, 0);
    std::vector<uint16_t> W(size_t(rows) * cols), R(size_t(rows) * ld);
    cudaMemcpy(W.data(), d_W, W.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(R.data(), d_R, R.size() * 2, cudaMemcpyDeviceToHost);
    bool eq = true;
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < ld; ++k)
            eq &= R[size_t(r) * ld + k] == (k < cols ? W[size_t(k) * rows + r] : uint16_t(0x7b7b));
    check(eq, std::string(c->name) + ": dequant_rows == dequant transposed (rows=" + std::to_string(rows) +
              " cols=" + std::to_string(cols) + " ld=" + std::to_string(ld) + ")");
    cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_W); cudaFree(d_R);
}

// A row range of dequant_rows is exactly the same rows of the whole matrix, bit for bit, and writes nothing outside the
// range: the trellis' k-major stride is the matrix's full row-tile count, so a range is a pointer advance and not a
// smaller matrix (the head dump of 4c walks a 200K-row matrix this way).
void rows_range_identity(const x3::X3Codec* c, int rows, int cols) {
    std::vector<uint16_t> trellis(size_t(rows / 16) * (cols / 16) * c->words);
    for (auto& v : trellis) v = uint16_t(lcg() >> 13);
    std::vector<half> suh(cols), svh(rows);
    for (auto& v : suh) v = __float2half(0.5f + rnd());
    for (auto& v : svh) v = __float2half(0.5f + rnd());
    uint16_t* d_t = dev_up(trellis);
    half* d_suh = dev_up(suh);
    half* d_svh = dev_up(svh);
    half *d_W = nullptr, *d_R = nullptr;
    cudaMalloc(&d_W, size_t(rows) * cols * sizeof(half));
    cudaMalloc(&d_R, size_t(rows) * cols * sizeof(half));
    c->dequant_rows(d_W, cols, d_t, d_suh, d_svh, rows, cols, 0);
    std::vector<uint16_t> W(size_t(rows) * cols);
    cudaMemcpy(W.data(), d_W, W.size() * 2, cudaMemcpyDeviceToHost);
    bool eq = true;
    for (const auto& rg : std::vector<std::pair<int, int>>{{0, 128}, {128, 128}, {256, 128}, {128, 256}}) {
        cudaMemset(d_R, 0x7b, size_t(rows) * cols * sizeof(half));   // sentinel outside the range
        c->dequant_rows_range(d_R, cols, d_t, d_suh, d_svh, rows, cols, rg.first, rg.second, 0);
        std::vector<uint16_t> R(size_t(rows) * cols);
        cudaMemcpy(R.data(), d_R, R.size() * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < R.size(); ++i) {
            const size_t r = i / size_t(cols), k = i % size_t(cols);
            eq &= R[i] == (r < size_t(rg.second) ? W[(r + size_t(rg.first)) * size_t(cols) + k] : uint16_t(0x7b7b));
        }
    }
    check(eq, std::string(c->name) + ": dequant_rows_range == dequant_rows of the same rows (rows=" + std::to_string(rows) +
              " cols=" + std::to_string(cols) + ")");
    cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_W); cudaFree(d_R);
}

// Straight-to-int8 reconstruct must equal the engine's own quantise (int8_quant_rows) applied to
// dequant_rows' output, bit for bit: every code byte and every scale bit.
void i8_identity(const x3::X3Codec* c, int rows, int cols) {
    std::vector<uint16_t> trellis(size_t(rows / 16) * (cols / 16) * c->words);
    for (auto& v : trellis) v = uint16_t(lcg() >> 13);
    std::vector<half> suh(cols), svh(rows);
    for (auto& v : suh) v = __float2half(0.5f + rnd());
    for (auto& v : svh) v = __float2half(0.5f + rnd());
    uint16_t* d_t = dev_up(trellis);
    half* d_suh = dev_up(suh);
    half* d_svh = dev_up(svh);
    half* d_W = nullptr;
    int8_t *d_q = nullptr, *d_qref = nullptr, *d_tmp = nullptr;
    float *d_sc = nullptr, *d_sc_ref = nullptr;
    cudaMalloc(&d_W, size_t(rows) * cols * sizeof(half));
    cudaMalloc(&d_q, size_t(rows) * cols);
    cudaMalloc(&d_qref, size_t(rows) * cols);
    cudaMalloc(&d_tmp, size_t(rows) * cols);
    cudaMalloc(&d_sc, size_t(rows) * 4);
    cudaMalloc(&d_sc_ref, size_t(rows) * 4);
    c->dequant_rows(d_W, cols, d_t, d_suh, d_svh, rows, cols, 0);
    // load-time path (X3Format::load): the engine's quantise kernel into a throwaway int8 buffer, keep the scales
    tqllm_cuda::int8_quant_rows(d_W, rows, cols, cols, d_tmp, d_sc, 0);
    c->dequant_rows_i8(d_q, cols, d_t, d_suh, d_svh, rows, cols, d_sc, 0);
    // reference path: the engine's per-chunk quantise kernel on the same FP16 values
    tqllm_cuda::int8_quant_rows(d_W, rows, cols, cols, d_qref, d_sc_ref, 0);
    cudaError_t err = cudaDeviceSynchronize();
    check(err == cudaSuccess, std::string(c->name) + ": i8 launch (" + cudaGetErrorString(err) + ")");
    std::vector<int8_t> q(size_t(rows) * cols), qref(size_t(rows) * cols);
    std::vector<float> sc(rows), sc_ref(rows);
    cudaMemcpy(q.data(), d_q, q.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(qref.data(), d_qref, qref.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(sc.data(), d_sc, sc.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sc_ref.data(), d_sc_ref, sc_ref.size() * 4, cudaMemcpyDeviceToHost);
    bool eq = std::memcmp(q.data(), qref.data(), q.size()) == 0 && std::memcmp(&sc[0], &sc_ref[0], sc.size() * 4) == 0;
    check(eq, std::string(c->name) + ": dequant_rows_i8 == int8_quant_rows(dequant_rows) (rows=" + std::to_string(rows) +
              " cols=" + std::to_string(cols) + ")");
    cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_W); cudaFree(d_q); cudaFree(d_qref); cudaFree(d_tmp);
    cudaFree(d_sc); cudaFree(d_sc_ref);
}

int g_sms = 0;
int num_sms() {
    if (!g_sms) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0);
        g_sms = v > 0 ? v : 82;
    }
    return g_sms;
}

// The weights a tile stands for, read by a plain bit-by-bit decoder on the host: weight t is the 16 bits that end at bit
// (t + 1) * K of the tile's ring (words of 32 bits, high bit first), hashed, its four bytes summed. The kernels' tile before the
// Hadamard steps must hold these 256 values. Sorted: where a weight sits in its tile is the reconstruct's part, equal for every K.
void host_decode(const x3::X3Codec* c, int K) {
    const int rows = 128, cols = 128, words32 = 8 * K;
    std::vector<uint16_t> trellis(size_t(rows / 16) * (cols / 16) * c->words);
    for (auto& v : trellis) v = uint16_t(lcg() >> 13);
    std::vector<half> one(128, __float2half(1.f));
    uint16_t* d_t = dev_up(trellis);
    half *d_one = dev_up(one), *d_W = nullptr;
    cudaMalloc(&d_W, size_t(rows) * cols * sizeof(half));
    c->dequant(d_W, d_t, d_one, d_one, rows, cols, 0);
    const std::vector<half> h = down(d_W, size_t(rows) * cols);
    std::vector<float> W(h.size());
    for (size_t i = 0; i < W.size(); ++i) W[i] = __half2float(h[i]);
    for (int axis = 0; axis < 2; ++axis)  // H128 is its own inverse
        for (int l = 0; l < 128; ++l)
            for (int step = 1; step < 128; step *= 2)
                for (int i = 0; i < 128; ++i)
                    if (!(i & step)) {
                        float& a = axis ? W[size_t(i) * 128 + l] : W[size_t(l) * 128 + i];
                        float& b = axis ? W[size_t(i + step) * 128 + l] : W[size_t(l) * 128 + i + step];
                        const float u = a, v = b;
                        a = (u + v) * 0.70710678f;
                        b = (u - v) * 0.70710678f;
                    }
    float worst = 0.f;
    for (int kb = 0; kb < 8; ++kb)
        for (int nb = 0; nb < 8; ++nb) {
            const auto* ring = reinterpret_cast<const uint32_t*>(&trellis[size_t(kb * 8 + nb) * c->words]);
            std::vector<float> want, got;
            for (int t = 0; t < 256; ++t) {
                uint32_t w = 0;
                for (int b = 0; b < 16; ++b) {
                    const int at = ((t + 1) * K - 16 + b + words32 * 32) % (words32 * 32);
                    w = w << 1 | (ring[at / 32] >> (31 - at % 32) & 1u);
                }
                w *= 0x83DCD12Du;
                want.push_back(float((w & 255) + (w >> 8 & 255) + (w >> 16 & 255) + (w >> 24)));
                got.push_back(W[size_t(kb * 16 + t / 16) * 128 + nb * 16 + t % 16]);
            }
            std::sort(want.begin(), want.end());
            std::sort(got.begin(), got.end());
            // 0x1eee and 0xc931 as numbers: the codebook's step and offset (the sum starts at half 1024.0, one per unit)
            for (int t = 0; t < 256; ++t)
                worst = std::max(worst, std::fabs(got[t] - ((1024.f + want[t]) * 0.0067673f - 10.3828f)));
        }
    check(worst < 0.02f, std::string(c->name) + ": tile == host bit-by-bit decode (worst " + std::to_string(worst) + ")");
    cudaFree(d_t); cudaFree(d_one); cudaFree(d_W);
}

// The window GEMV (gemv_window.cuh, the serving default): one part, n = 1..16. Column j must be
// bit-identical for every n (the verify batch equals decode), and the output must match dequant +
// host GEMV to bf16 rounding of y.
void window_identity(const x3::X3Codec* c, int rows, int cols) {
    if (!c->window) return;
    const int tiles = (rows / 16) * (cols / 16);
    std::vector<uint16_t> trellis(size_t(tiles) * c->words);
    for (auto& v : trellis) v = uint16_t(lcg() >> 13);
    std::vector<half> suh(cols), svh(rows);
    for (auto& v : suh) v = __float2half(0.5f + rnd());
    for (auto& v : svh) v = __float2half(0.5f + rnd());
    std::vector<half> x(size_t(cols) * x3::XW_MAX_N);   // [n][cols], the window kernels' layout
    for (auto& v : x) v = __float2half(rnd());

    uint16_t* d_t = dev_up(trellis);
    half* d_suh = dev_up(suh);
    half* d_svh = dev_up(svh);
    half* d_x = dev_up(x);
    __nv_bfloat16* d_y = nullptr;
    cudaMalloc(&d_y, size_t(x3::XW_MAX_N) * rows * sizeof(__nv_bfloat16));
    void* d_ws = nullptr;
    const int one_row[1] = {rows};
    cudaMalloc(&d_ws, x3::xw_scratch_bytes(one_row, 1, cols, num_sms()));

    auto run = [&](int n) {
        cudaMemset(d_y, 0, size_t(n) * rows * sizeof(__nv_bfloat16));
        x3::XwList L;
        x3::xw_begin(L, cols, n);
        x3::xw_add(L, d_t, d_suh, d_svh, rows, 0, num_sms());
        x3::xw_bind_scratch(L, d_ws);
        c->window(L, d_x, d_y, rows, 0);
        cudaError_t err = cudaDeviceSynchronize();
        check(err == cudaSuccess, std::string(c->name) + ": window launch (" + cudaGetErrorString(err) + ")");
        std::vector<__nv_bfloat16> y(size_t(n) * rows);
        cudaMemcpy(y.data(), d_y, y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        return y;
    };

    const std::vector<__nv_bfloat16> y16 = run(x3::XW_MAX_N);
    bool eq = true;
    for (int n = 1; n < x3::XW_MAX_N && eq; ++n) {
        const std::vector<__nv_bfloat16> yn = run(n);
        eq = std::memcmp(yn.data(), y16.data(), yn.size() * sizeof(__nv_bfloat16)) == 0;
    }
    // Cross-check upper batch half (cols 8..15, NB = 2) bit-for-bit against single-column NB = 1 launches.
    for (int col = 8; col < x3::XW_MAX_N && eq; ++col) {
        cudaMemset(d_y, 0, size_t(rows) * sizeof(__nv_bfloat16));
        x3::XwList L;
        x3::xw_begin(L, cols, 1);
        x3::xw_add(L, d_t, d_suh, d_svh, rows, 0, num_sms());
        x3::xw_bind_scratch(L, d_ws);
        c->window(L, d_x + size_t(col) * cols, d_y, rows, 0);
        cudaError_t err = cudaDeviceSynchronize();
        check(err == cudaSuccess, std::string(c->name) + ": window NB=1 upper-col launch (" + cudaGetErrorString(err) + ")");
        std::vector<__nv_bfloat16> yc(static_cast<size_t>(rows));
        cudaMemcpy(yc.data(), d_y, yc.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        eq = std::memcmp(yc.data(), y16.data() + size_t(col) * rows, yc.size() * sizeof(__nv_bfloat16)) == 0;
    }
    check(eq, std::string(c->name) + ": window column bit-identical n=1..16 (rows=" + std::to_string(rows) +
              " cols=" + std::to_string(cols) + ")");

    // The f32-output entry point (the format's matvec_f32): the bf16 path's values widened to f32, bit for bit, at
    // every n - the out stage rounds to bf16 and stores that value as f32, so an engine dropping its own bf16 -> f32
    // pass cannot move a number.
    if (c->window_f32) {
        float* d_yf = nullptr;
        cudaMalloc(&d_yf, size_t(x3::XW_MAX_N) * rows * sizeof(float));
        auto runf = [&](int n) {
            cudaMemset(d_yf, 0x5c, size_t(n) * rows * sizeof(float));   // rows the kernel must write are overwritten
            x3::XwList L;
            x3::xw_begin(L, cols, n);
            x3::xw_add(L, d_t, d_suh, d_svh, rows, 0, num_sms());
            x3::xw_bind_scratch(L, d_ws);
            c->window_f32(L, d_x, d_yf, rows, 0);
            cudaError_t err = cudaDeviceSynchronize();
            check(err == cudaSuccess, std::string(c->name) + ": window_f32 launch (" + cudaGetErrorString(err) + ")");
            std::vector<float> yf(size_t(n) * rows);
            cudaMemcpy(yf.data(), d_yf, yf.size() * sizeof(float), cudaMemcpyDeviceToHost);
            return yf;
        };
        bool eqf = true;
        for (int n = 1; n <= x3::XW_MAX_N && eqf; ++n) {
            const std::vector<__nv_bfloat16> yn = run(n);
            const std::vector<float> yf = runf(n);
            for (size_t i = 0; i < yn.size() && eqf; ++i)
                if (yf[i] != __bfloat162float(yn[i])) eqf = false;
        }
        check(eqf, std::string(c->name) + ": window_f32 == f32(window) bit for bit n=1..16 (rows=" + std::to_string(rows) +
                  " cols=" + std::to_string(cols) + ")");
        cudaFree(d_yf);
    }

    // accuracy against the dequantised matrix (dequant emits [in][out], row stride = rows)
    half* d_W = nullptr;
    cudaMalloc(&d_W, size_t(rows) * cols * sizeof(half));
    c->dequant(d_W, d_t, d_suh, d_svh, rows, cols, 0);
    std::vector<half> W(size_t(rows) * cols);
    cudaMemcpy(W.data(), d_W, W.size() * sizeof(half), cudaMemcpyDeviceToHost);
    const std::vector<__nv_bfloat16> y1 = run(1);
    double se = 0.0, den = 1e-12;
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (int c2 = 0; c2 < cols; ++c2)
            acc += double(__half2float(x[size_t(c2)])) * double(__half2float(W[size_t(c2) * rows + r]));
        const double diff = double(__bfloat162float(y1[size_t(r)])) - acc;
        se += diff * diff; den += acc * acc;
    }
    const double rel = std::sqrt(se / double(rows)) / (std::sqrt(den / double(rows)) + 1e-12);
    check(rel < 2e-2, std::string(c->name) + ": window vs dequant+host GEMV (rel=" + std::to_string(rel) + ")");
    if (rel >= 2e-2) std::fprintf(stderr, "  %s rows=%d cols=%d window rel=%.3e\n", c->name, rows, cols, rel);

    cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_x); cudaFree(d_y); cudaFree(d_ws); cudaFree(d_W);
}

void test_row(const x3::X3Codec* c, int rows, int cols) {
    const int tiles = (rows / 16) * (cols / 16);
    const size_t trellis_words = size_t(tiles) * c->words;

    std::vector<uint16_t> trellis(trellis_words);
    for (auto& v : trellis) v = uint16_t(lcg() >> 13);
    std::vector<half> suh(cols), svh(rows);
    for (auto& v : suh) v = __float2half(0.5f + rnd());
    for (auto& v : svh) v = __float2half(0.5f + rnd());

    uint16_t* d_t = dev_up(trellis);
    half* d_suh = dev_up(suh);
    half* d_svh = dev_up(svh);

    // dequant -> W [rows][cols]
    std::vector<half> W(size_t(rows) * cols);
    half* d_W = nullptr;
    cudaMalloc(&d_W, W.size() * sizeof(half));
    c->dequant(d_W, d_t, d_suh, d_svh, rows, cols, 0);
    cudaMemcpy(W.data(), d_W, W.size() * sizeof(half), cudaMemcpyDeviceToHost);

    // dequant must produce finite values.
    bool finite = true;
    for (half h : W) { const float f = __half2float(h); if (!std::isfinite(f)) finite = false; }
    check(finite, std::string(c->name) + std::string(": dequant finite"));

    for (int n : {1, 4, 7}) {
        if (n > 1 && !c->has_x3v) continue;
        std::vector<half> x(size_t(cols) * n);
        for (auto& v : x) v = __float2half(rnd());
        std::vector<float> A(size_t(n) * cols);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < cols; ++i) A[size_t(j) * cols + i] = __half2float(x[size_t(i) * n + j]);
        float* d_A = dev_up(A);
        float* d_C = nullptr;
        cudaMalloc(&d_C, size_t(n) * rows * sizeof(float));
        half* d_had = nullptr;
        cudaMalloc(&d_had, size_t(n) * cols * sizeof(half));
        int* d_locks = nullptr;
        const size_t lb = c->ws_bytes(cols, rows);
        if (lb) { cudaMalloc(&d_locks, lb); cudaMemset(d_locks, 0, lb); }

        c->gemv(d_A, d_t, d_C, n, cols, rows, d_suh, d_had, d_svh, d_locks, 0);
        cudaError_t err = cudaDeviceSynchronize();
        check(err == cudaSuccess, std::string(c->name) + ": gemv launch (" + cudaGetErrorString(err) + ")");

        std::vector<float> C(size_t(n) * rows);
        cudaMemcpy(C.data(), d_C, C.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // Host reference in the fork's convention (tests/test-paw-x3-frac.cpp decode_what): the
        // reconstructed W is [in][out] (row = in, col = out) and y = x . W, reduction over `in`.
        // So for a stored W[rows][cols] with rows=out, cols=in the element (in,out) is W[in*cols+out].
        double se = 0.0, den = 1e-12;
        for (int j = 0; j < n; ++j)
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int c2 = 0; c2 < cols; ++c2)
                    acc += double(__half2float(x[size_t(c2) * n + j])) * double(__half2float(W[size_t(c2) * cols + r]));
                const double diff = C[size_t(j) * rows + r] - acc;
                se += diff * diff; den += acc * acc;
            }
        const double rel = std::sqrt(se / double(size_t(n) * rows)) / (std::sqrt(den / double(size_t(n) * rows)) + 1e-12);
        // n == 1 runs the int8 sq path (activations quantised to int8), so it is ~2% off the exact
        // GEMV by construction; its true reference is the Phase R sq implementation. n >= 2 is the
        // exact fp16 x3v path and must match to 2e-3.
        const double thr = (n == 1) ? 5e-2 : 2e-3;
        check(rel < thr, std::string(c->name) + ": matvec vs dequant+host GEMV n=" + std::to_string(n) +
                         " (rel=" + std::to_string(rel) + ")");
        if (rel >= thr) std::fprintf(stderr, "  %s rows=%d cols=%d n=%d rel=%.3e\n", c->name, rows, cols, n, rel);

        cudaFree(d_A); cudaFree(d_C); cudaFree(d_had);
        if (d_locks) cudaFree(d_locks);
    }

    // Width independence: the x3v path processes batch columns independently, so column j of an
    // n=7 call must equal column j of an n=4 call on the same input.
    if (c->has_x3v) {
        const int n7 = 7, n4 = 4;
        std::vector<half> x(size_t(cols) * n7);
        for (auto& v : x) v = __float2half(rnd());
        auto run = [&](int n) {
            std::vector<float> A(size_t(n) * cols);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < cols; ++i) A[size_t(j) * cols + i] = __half2float(x[size_t(i) * n7 + j]);
            float* dA = dev_up(A);
            float* dC = nullptr; cudaMalloc(&dC, size_t(n) * rows * 4);
            half* dH = nullptr; cudaMalloc(&dH, size_t(n) * cols * 2);
            std::vector<float> C(size_t(n) * rows);
            c->gemv(dA, d_t, dC, n, cols, rows, d_suh, dH, d_svh, nullptr, 0);
            cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
            cudaFree(dA); cudaFree(dC); cudaFree(dH);
            return C;
        };
        const std::vector<float> C7 = run(n7), C4 = run(n4);
        bool eq = true; double mx = 0.0;
        for (int j = 0; j < n4; ++j)
            for (int r = 0; r < rows; ++r) {
                const double d = std::fabs(double(C7[size_t(j) * rows + r]) - double(C4[size_t(j) * rows + r]));
                if (C7[size_t(j) * rows + r] != C4[size_t(j) * rows + r]) eq = false;
                if (d > mx) mx = d;
            }
        check(eq, std::string(c->name) + ": width independence n=4 col == n=7 col (maxdiff=" + std::to_string(mx) + ")");
    }

    // Kernel contract: column j of an X3 matvec is bit-identical for every n in 1..8, so decode
    // (n=1) matches the batched verify token-for-token.
    if (c->has_x3v) {
        const int nmax = 8;
        std::vector<half> x(size_t(cols) * nmax);
        for (auto& v : x) v = __float2half(rnd());
        auto run = [&](int n) {
            std::vector<float> A(size_t(n) * cols);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < cols; ++i) A[size_t(j) * cols + i] = __half2float(x[size_t(i) * nmax + j]);
            float* dA = dev_up(A);
            float* dC = nullptr; cudaMalloc(&dC, size_t(n) * rows * 4);
            half* dH = nullptr; cudaMalloc(&dH, size_t(n) * cols * 2);
            std::vector<float> C(size_t(n) * rows);
            c->gemv(dA, d_t, dC, n, cols, rows, d_suh, dH, d_svh, nullptr, 0);
            cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
            cudaFree(dA); cudaFree(dC); cudaFree(dH);
            return C;
        };
        const std::vector<float> C8 = run(nmax);
        bool eq = true;
        for (int n = 1; n < nmax && eq; ++n) {
            const std::vector<float> Cn = run(n);
            for (int j = 0; j < n && eq; ++j)
                for (int r = 0; r < rows && eq; ++r)
                    if (Cn[size_t(j) * rows + r] != C8[size_t(j) * rows + r]) eq = false;
        }
        check(eq, std::string(c->name) + ": column bit-identical across n=1..8");
    }

    cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_W);
}

// A dense two-part X3 tensor (unequal parts: not an expert bank) built in memory and loaded through the registry.
// tensor_rows: the tensor's own row count when the record stores more (0: the same).
Mat dense_x3(const WeightFormat* wf, const int* part_rows, int nparts, int cols, int tensor_rows = 0, std::vector<char>* keep = nullptr) {
    std::vector<char> raw;
    auto put = [&](const void* p, size_t n) { const char* b = static_cast<const char*>(p); raw.insert(raw.end(), b, b + n); };
    for (int p = 0; p < nparts; ++p) {
        const X3Record rec = x3_record_make(part_rows[p], cols, 32, X3_CODEC_MUL1);
        put(&rec, sizeof rec);
        for (size_t i = 0; i < size_t(part_rows[p] / 16) * (cols / 16) * 32; ++i) { const uint16_t w = uint16_t(lcg() >> 16); put(&w, 2); }
        for (int i = 0; i < cols + part_rows[p]; ++i) { const half h = __float2half(0.5f + rnd()); put(&h, 2); }
    }
    Upload up = [](const void* h, size_t bytes) -> const void* {
        void* d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess) return nullptr;
        cudaMemcpy(d, h, bytes, cudaMemcpyDeviceToHost);
        return d;
    };
    int rows = 0;
    for (int p = 0; p < nparts; ++p) rows += part_rows[p];
    if (keep) *keep = raw;
    return wf->load(raw, tensor_rows ? tensor_rows : rows, cols, up, 0);
}

// A head stored with its rows rounded up to 128 (Muse: 202,048 tokens in 202,112 rows): every output holds the first rows of
// the full matrix, bit for bit, and nothing is written past them.
void format_padded_rows() {
    const WeightFormat* wf = weight_format(GGML_X3);
    if (!wf) return;
    const int cols = 256, stored = 384, rows = 320, guard = 128;
    std::vector<char> raw;
    const Mat full = dense_x3(wf, &stored, 1, cols, 0, &raw);
    Upload up = [](const void* h, size_t bytes) -> const void* {
        void* d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess) return nullptr;
        cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);
        return d;
    };
    Mat m;
    try { m = wf->load(raw, rows, cols, up, 0); } catch (const std::runtime_error& e) {
        check(false, std::string("x3 loads a matrix stored with extra rows (") + e.what() + ")");
        return;
    }
    check(m.rows == rows, "x3 padded matrix keeps the tensor's row count");
    for (const int bad : {256, 384 + 64}) {
        bool threw = false;
        try { wf->load(raw, bad, cols, up, 0); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "x3 refuses " + std::to_string(bad) + " rows for a record of 384");
    }
    for (int n : {1, 3, wf->max_matvec_cols()}) {
        std::vector<half> x(size_t(n) * cols);
        for (auto& v : x) v = __float2half(rnd());
        half* d_x = dev_up(x);
        const auto run = [&](const Mat& w, bool f32) {
            const size_t e = f32 ? 4 : 2, total = size_t(n) * w.rows + guard;
            char* y = nullptr;
            cudaMalloc(&y, total * e);
            cudaMemset(y, 0x5c, total * e);
            if (f32) wf->matvec_f32(w, d_x, reinterpret_cast<float*>(y), n, 0);
            else wf->matvec(w, d_x, reinterpret_cast<__nv_bfloat16*>(y), n, 0);
            std::vector<char> h = down(y, total * e);
            cudaFree(y);
            return h;
        };
        for (const bool f32 : {false, true}) {
            const size_t e = f32 ? 4 : 2;
            const std::vector<char> a = run(full, f32), b = run(m, f32);
            bool eq = true, clean = true;
            for (int j = 0; j < n; ++j) eq &= std::memcmp(&a[size_t(j) * stored * e], &b[size_t(j) * rows * e], rows * e) == 0;
            for (size_t i = size_t(n) * rows * e; i < b.size(); ++i) clean &= b[i] == 0x5c;
            check(eq, std::string("x3 padded ") + (f32 ? "matvec_f32" : "matvec") + " == the full matrix's first rows, n=" + std::to_string(n));
            check(clean, std::string("x3 padded ") + (f32 ? "matvec_f32" : "matvec") + " writes nothing past the last row, n=" + std::to_string(n));
        }
        cudaFree(d_x);
    }
    const auto weights = [&](const Mat& w, int row0, int nrows, bool range) {
        const size_t bytes = size_t(nrows + guard) * cols * 2;
        half* o = nullptr;
        cudaMalloc(&o, bytes);
        cudaMemset(o, 0x5c, bytes);
        if (range) check(wf->dequant_rows_h(w, o, row0, nrows, 0), "x3 dequant_rows_h takes rows " + std::to_string(row0) + "+" + std::to_string(nrows));
        else wf->dequant_h(w, o, 0);
        std::vector<char> h = down(reinterpret_cast<char*>(o), bytes);
        cudaFree(o);
        return h;
    };
    const std::vector<char> W = weights(full, 0, stored, false);
    const size_t rb = size_t(cols) * 2;
    const auto same = [&](const std::vector<char>& got, int row0, int nrows) {
        bool ok = std::memcmp(got.data(), &W[size_t(row0) * rb], size_t(nrows) * rb) == 0;
        for (size_t i = size_t(nrows) * rb; i < got.size(); ++i) ok &= got[i] == 0x5c;
        return ok;
    };
    check(same(weights(m, 0, rows, false), 0, rows), "x3 padded dequant_h == the full matrix's first rows, nothing past them");
    check(same(weights(m, 128, 128, true), 128, 128), "x3 padded dequant_rows_h, a whole tile");
    check(same(weights(m, 128, 192, true), 128, 192), "x3 padded dequant_rows_h, up to the last row");
    check(same(weights(m, 256, 64, true), 256, 64), "x3 padded dequant_rows_h, only the last rows");
}

// The format seam the engine calls: a dense X3 matrix loaded through the weight-format registry must answer
// matvec_f32 with its bf16 matvec's values widened, bit for bit (two row parts, so the out stage writes at an
// out_off). If the override is not wired the base throws and every dense projection silently pays a bf16 scratch
// and a conversion pass again.
void format_matvec_f32() {
    const WeightFormat* wf = weight_format(GGML_X3);
    check(wf != nullptr, "x3 is in the weight-format registry");
    if (!wf) return;
    const int cols = 256, pr[2] = {256, 128};   // unequal parts: not an expert bank
    const int rows = pr[0] + pr[1];
    const Mat m = dense_x3(wf, pr, 2, cols);
    check(m.fmt == wf, "x3 tensor keeps the x3 format");
    for (int n : {1, 4}) {
        std::vector<half> x(size_t(n) * cols);
        for (auto& v : x) v = __float2half(rnd());
        half* d_x = dev_up(x);
        __nv_bfloat16* d_y = nullptr;
        float* d_yf = nullptr;
        cudaMalloc(&d_y, size_t(n) * rows * sizeof(__nv_bfloat16));
        cudaMalloc(&d_yf, size_t(n) * rows * sizeof(float));
        cudaMemset(d_yf, 0x5c, size_t(n) * rows * sizeof(float));
        wf->matvec(m, d_x, d_y, n, 0);
        bool threw = false;
        try {
            wf->matvec_f32(m, d_x, d_yf, n, 0);
        } catch (const std::runtime_error& e) {
            threw = true;
            check(false, std::string("x3 matvec_f32 is wired (") + e.what() + ")");
        }
        cudaError_t err = cudaDeviceSynchronize();
        check(err == cudaSuccess, std::string("x3 matvec_f32 launch (") + cudaGetErrorString(err) + ")");
        if (!threw) {
            const std::vector<__nv_bfloat16> y = down(d_y, size_t(n) * rows);
            const std::vector<float> yf = down(d_yf, size_t(n) * rows);
            bool eq = true;
            // the window kernel stores the BF16 value as FP32; the x3v path keeps the FP32 sum the BF16 one is rounded from
            const bool rounded = !tqllm::debug_on("x3v");
            for (size_t i = 0; i < y.size() && eq; ++i)
                eq = rounded ? yf[i] == __bfloat162float(y[i]) : __bfloat162float(__float2bfloat16(yf[i])) == __bfloat162float(y[i]);
            check(eq, "x3 matvec_f32 == f32(matvec) bit for bit, n=" + std::to_string(n));
        }
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_yf);
    }
}

// The other format seam the engine calls: a dense X3 matrix answers dequant_rows_h with exactly the rows dequant_h
// writes, bit for bit, across a part boundary, and writes nothing outside the range. A format that does not implement
// it says so (false) instead of silently handing back an unwritten buffer: the 4c head dump walks a 200K-row lm_head
// in chunks because the engine has no whole-matrix FP16 scratch.
void format_dequant_rows_h() {
    const WeightFormat* wf = weight_format(GGML_X3);
    if (!wf) return;
    const int cols = 256, pr[2] = {256, 128};
    const int rows = pr[0] + pr[1];
    const Mat m = dense_x3(wf, pr, 2, cols);
    half* d_all = nullptr;
    cudaMalloc(&d_all, size_t(rows) * cols * sizeof(half));
    wf->dequant_h(m, d_all, 0);
    const std::vector<uint16_t> W = down(reinterpret_cast<uint16_t*>(d_all), size_t(rows) * cols);
    bool wired = true, eq = true;
    for (const auto& rg : std::vector<std::pair<int, int>>{{0, 128}, {128, 128}, {256, 128}}) {
        half* d_p = nullptr;
        cudaMalloc(&d_p, size_t(rg.second) * cols * sizeof(half));
        cudaMemset(d_p, 0x7b, size_t(rg.second) * cols * sizeof(half));   // sentinel: nothing may be written outside
        wired &= wf->dequant_rows_h(m, d_p, rg.first, rg.second, 0);
        const std::vector<uint16_t> R = down(reinterpret_cast<uint16_t*>(d_p), size_t(rg.second) * cols);
        for (size_t i = 0; i < R.size(); ++i) eq &= R[i] == W[size_t(rg.first + i / size_t(cols)) * size_t(cols) + i % size_t(cols)];
        cudaFree(d_p);
    }
    check(wired, "x3 dequant_rows_h is wired");
    check(eq, "x3 dequant_rows_h == the same rows of dequant_h bit for bit, across a part boundary");
    half* d_p = nullptr;
    cudaMalloc(&d_p, size_t(128) * cols * sizeof(half));
    check(!wf->dequant_rows_h(m, d_p, 64, 128, 0), "x3 dequant_rows_h refuses a range off a 128-row tile");
    check(!wf->dequant_rows_h(m, d_p, 256, 256, 0), "x3 dequant_rows_h refuses a range past the last row");
    cudaFree(d_p); cudaFree(d_all);
}

}  // namespace

int main() {
    tqllm::skip_test_without_mma("x3_format");
    int count = 0;
    const x3::X3Codec* table = x3::x3_codec_table(count);
    check(count >= 10, "codec table has the mul1 K rows (K1.0..K6.0) + testscalar");
    bool has_k5 = false, has_k6 = false, has_k8 = false;
    for (int i = 0; i < count; ++i) {
        if (table[i].words == 80) has_k5 = true;   // 16*K uint16 per tile: K = 5
        if (table[i].words == 96) has_k6 = true;   // K = 6
        if (table[i].id == X3_CODEC_MUL1 && table[i].words == 128) has_k8 = true;   // K = 8: an output head
    }
    check(has_k5, "codec table has mul1 K5.0 (80 uint16 per 16x16 tile)");
    check(has_k6, "codec table has mul1 K6.0 (96 uint16 per 16x16 tile)");
    check(has_k8, "codec table has mul1 K8.0 (128 uint16 per 16x16 tile)");
    for (int i = 0; i < count; ++i) {
        test_row(&table[i], 256, 256);
        if (table[i].id == X3_CODEC_MUL1 && table[i].words % 16 == 0) host_decode(&table[i], int(table[i].words) / 16);
        rows_identity(&table[i], 256, 384, 392);
        rows_identity(&table[i], 384, 256, 256);
        rows_range_identity(&table[i], 384, 256);
        rows_range_identity(&table[i], 384, 6144);   // the head's column count
        i8_identity(&table[i], 256, 256);
        i8_identity(&table[i], 256, 384);
        i8_identity(&table[i], 384, 256);
        window_identity(&table[i], 256, 128);    // myn = 1 < PF
        window_identity(&table[i], 256, 256);
        window_identity(&table[i], 256, 384);    // odd myn = 3 (refill + tail fold)
        window_identity(&table[i], 1024, 6144);  // kparts > 1
        if (table[i].words >= 80) window_identity(&table[i], 1024, 5632);  // K5/K6 odd myn = 11 with kp = 4
        if (table[i].has_x3v) col_identity(&table[i], 8448, 5120);  // size_n>8192 -> CFG1
    }
    format_matvec_f32();
    format_dequant_rows_h();
    format_padded_rows();
    if (g_ok) std::printf("x3_format: OK\n");
    return g_ok ? 0 : 1;
}
