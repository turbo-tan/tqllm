// Vulkan backend kernel oracles: every shader against a host FP32 / FP64 reference on random inputs. Exit 77 (skipped)
// when the machine has no Vulkan GPU. --bench: matvec bandwidth on decode-sized matrices.
#include "dequant.hpp"
#include "gguf.hpp"
#include "vk_device.hpp"
#include "vk_layout.hpp"
#include "vk_shaders.hpp"
#include "cpu_kquant.hpp"
#include "cpu_moe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace tqllm;
using vk::Arg;
using vk::Buffer;
using vk::Graph;
namespace cpu = tqllm::cpu;

namespace {
int failures = 0;
void expect(bool ok, const std::string & what) {
    if (!ok) { std::cerr << "FAIL " << what << '\n'; ++failures; }
}
std::mt19937 rng(1234);
float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }

uint32_t words(uint32_t type, uint32_t cols) {
    switch (type) {
        case GGML_Q4_K: return cols / 256 * 36;
        case GGML_Q5_K: return cols / 256 * 44;
        case GGML_Q6_K: return cols / 256 * 105;
        default: return cols / 32 * 17;
    }
}
const char * suffix(uint32_t type) {
    switch (type) {
        case GGML_Q4_K: return "q4_k";
        case GGML_Q5_K: return "q5_k";
        case GGML_Q6_K: return "q6_k";
        default: return "q8_0";
    }
}
// random blocks with FP16 scales in a realistic range (raw random bytes would give infinities)
std::vector<unsigned char> random_rows(uint32_t type, uint32_t cols, uint32_t rows) {
    uint64_t elems, bytes;
    if (!gguf_block_layout(type, elems, bytes)) throw std::logic_error("layout");
    std::vector<unsigned char> data(size_t(cols / elems) * bytes * rows);
    for (auto & b : data) b = uint8_t(rng() >> 24);
    auto half = [&](size_t at, float v) { const uint16_t h = float_to_half(v); std::memcpy(&data[at], &h, 2); };
    for (size_t k = 0; k < data.size(); k += bytes) {
        if (type == GGML_Q4_K || type == GGML_Q5_K) { half(k, uniform(0.001f, 0.02f)); half(k + 2, uniform(0.f, 0.01f)); }
        else if (type == GGML_Q6_K) half(k + 208, uniform(0.0005f, 0.004f));
        else half(k, uniform(0.001f, 0.02f));
    }
    return data;
}
Buffer upload(vk::Device & d, const void * p, size_t n) { Buffer b = d.device_buffer(n); d.upload(b, 0, p, n); return b; }
Buffer upload(vk::Device & d, const std::vector<float> & v) { return upload(d, v.data(), v.size() * 4); }
std::vector<float> download(vk::Device & d, const Buffer & b, size_t n) {
    std::vector<float> v(n); d.download(b, 0, v.data(), n * 4); return v;
}
std::vector<float> randoms(size_t n, float lo = -1.f, float hi = 1.f) {
    std::vector<float> v(n); for (auto & x : v) x = uniform(lo, hi); return v;
}
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
bool close(double a, double b, double tol) { return std::isfinite(a) && std::abs(a - b) <= tol; }

void test_matvec(vk::Device & d) {
    for (uint32_t type : {GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K})
        for (uint32_t cols : {256u, 768u, 4096u}) {
            const uint32_t rows = 7;
            auto w = random_rows(type, cols, rows);
            auto x = randoms(cols);
            Buffer wb = upload(d, w.data(), w.size()), xb = upload(d, x), yb = d.device_buffer(rows * 4);
            const size_t blocks = size_t(rows) * cols / 256;
            const auto split = type == GGML_Q6_K ? vk::q6k_split(w.data(), blocks)
                               : type == GGML_Q8_0 ? vk::q8_split(w.data(), size_t(rows) * cols / 32) : std::vector<unsigned char>(4);
            Buffer sb = upload(d, split.data(), split.size());
            const std::vector<float> y0(rows, 0.5f);
            std::vector<std::pair<std::string, int>> kernels{{std::string("matvec_") + suffix(type), 1}};
            if (type == GGML_Q4_K || type == GGML_Q5_K)
                for (int r : {1, 2, 4, 8}) kernels.push_back({std::string("mvk_") + suffix(type) + "_r" + std::to_string(r), r});
            if (type == GGML_Q6_K)
                for (int r : {1, 2, 4, 8}) kernels.push_back({"mvq6_r" + std::to_string(r), r});
            if (type == GGML_Q8_0)
                for (int r : {1, 2, 4}) kernels.push_back({"mvq8_r" + std::to_string(r), r});
            for (const auto & [kernel, per] : kernels)
            for (int acc = 0; acc < 2; ++acc) {
                d.upload(yb, 0, y0.data(), rows * 4);
                Graph g(d);
                const uint32_t push[4] = {cols, rows, words(type, cols), uint32_t(acc)};
                if (kernel.rfind("mvq6", 0) == 0) {
                    uint32_t q6[5] = {cols, rows, 0, 0, uint32_t(acc)};
                    vk::q6k_regions(blocks, q6[2], q6[3]);
                    g.dispatch(d.pipeline(kernel), {sb, xb, yb, sb}, q6, sizeof(q6), (rows + per - 1) / per);
                } else if (kernel.rfind("mvq8", 0) == 0) {
                    const uint32_t q8[4] = {cols, rows, vk::q8_d_word(size_t(rows) * cols / 32), uint32_t(acc)};
                    g.dispatch(d.pipeline(kernel), {sb, xb, yb, sb}, q8, sizeof(q8), (rows + per - 1) / per);
                } else if (kernel[1] == 'v') g.dispatch(d.pipeline(kernel), {wb, xb, yb, wb}, push, sizeof(push), (rows + per - 1) / per);
                else g.dispatch(d.pipeline(kernel), {wb, xb, yb}, push, sizeof(push), rows);
                g.run();
                const auto y = download(d, yb, rows);
                std::vector<float> row(cols);
                const size_t rb = w.size() / rows;
                double worst = 0;
                for (uint32_t r = 0; r < rows; ++r) {
                    dequantize_host(type, w.data() + r * rb, row.data(), cols);
                    double ref = acc ? y0[r] : 0.0, mag = 0;
                    for (uint32_t c = 0; c < cols; ++c) { ref += double(row[c]) * x[c]; mag += std::abs(double(row[c]) * x[c]); }
                    worst = std::max(worst, std::abs(y[r] - ref) / (mag + 1e-12));
                    expect(close(y[r], ref, 1e-5 * mag + 1e-6), kernel + " cols " + std::to_string(cols));
                }
                if (!acc) std::cout << kernel << " cols=" << cols << " max_rel=" << worst << '\n';
            }
            // embed: the row dequantised on the device equals the host dequantisation
            Buffer out = d.device_buffer(cols * 4), step = d.host_buffer(16);
            const uint32_t in[2] = {5, 0};
            std::memcpy(step.mapped, in, 8);
            Graph g(d);
            const uint32_t ep[2] = {cols, words(type, cols)};
            g.dispatch(d.pipeline(std::string("embed_") + suffix(type)), {wb, out, step}, ep, sizeof(ep), 1);
            g.run();
            const auto e = download(d, out, cols);
            std::vector<float> row(cols);
            dequantize_host(type, w.data() + 5 * (w.size() / rows), row.data(), cols);
            for (uint32_t c = 0; c < cols; ++c) expect(close(e[c], row[c], 1e-6 * std::abs(row[c]) + 1e-9), std::string("embed ") + suffix(type));
        }
}

// gate rows then up rows in one buffer: y = silu(gate . x) * (up . x)
void test_glu(vk::Device & d) {
    for (uint32_t type : {GGML_Q4_K, GGML_Q5_K})
        for (uint32_t cols : {256u, 4096u}) {
            const uint32_t rows = 7;
            auto w = random_rows(type, cols, 2 * rows);
            auto x = randoms(cols, -0.3f, 0.3f);
            Buffer wb = upload(d, w.data(), w.size()), xb = upload(d, x), yb = d.device_buffer(rows * 4);
            for (int per : {4, 8}) {
                if (per == 8 && type == GGML_Q5_K) continue;
                const std::string kernel = std::string("mvk_") + suffix(type) + "_glu_r" + std::to_string(per);
                Graph g(d);
                const uint32_t push[4] = {cols, rows, words(type, cols), 0};
                g.dispatch(d.pipeline(kernel), {wb, xb, yb, wb}, push, sizeof(push), (rows + per / 2 - 1) / (per / 2));
                g.run();
                const auto y = download(d, yb, rows);
                const size_t rb = w.size() / (2 * rows);
                std::vector<float> row(cols);
                for (uint32_t r = 0; r < rows; ++r) {
                    double dots[2], mag = 0;
                    for (int k = 0; k < 2; ++k) {
                        dequantize_host(type, w.data() + (r + k * rows) * rb, row.data(), cols);
                        dots[k] = 0;
                        for (uint32_t c = 0; c < cols; ++c) { dots[k] += double(row[c]) * x[c]; mag += std::abs(double(row[c]) * x[c]); }
                    }
                    const double ref = dots[0] / (1 + std::exp(-dots[0])) * dots[1];
                    expect(close(y[r], ref, 1e-5 * mag * (1 + std::abs(dots[0]) + std::abs(dots[1])) + 1e-6), kernel + " cols " + std::to_string(cols));
                }
            }
        }
}

// prompt matmul: n tokens (not a multiple of the 32-token tile) against the host FP64 product, every format
void test_matmul(vk::Device & d) {
    for (uint32_t type : {GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K})
        for (uint32_t cols : {256u, 4096u}) {
            const uint32_t rows = 70, n = 37;
            auto w = random_rows(type, cols, rows);
            auto x = randoms(size_t(n) * cols);
            const size_t blocks = size_t(rows) * cols / 256;
            uint32_t sw = 0, dw = 0;
            std::vector<unsigned char> dev = w;
            if (type == GGML_Q6_K) { dev = vk::q6k_split(w.data(), blocks); vk::q6k_regions(blocks, sw, dw); }
            if (type == GGML_Q8_0) { dev = vk::q8_split(w.data(), size_t(rows) * cols / 32); dw = vk::q8_d_word(size_t(rows) * cols / 32); }
            Buffer wb = upload(d, dev.data(), dev.size()), xb = upload(d, x), yb = d.device_buffer(size_t(n) * rows * 4);
            const uint32_t push[7] = {cols, rows, words(type, cols), n, 0, sw, dw};
            for (const std::string prefix : {"matmul_", "mmt_", "mm2_", "mm8_"}) {
            if (type == GGML_Q8_0 && prefix != "mm2_") continue;  // the split Q8_0 layout has one prompt kernel
            Graph g(d);
            const uint32_t per = prefix == "mm2_" ? 128 : 64, tok = prefix == "mm8_" ? 64 : 32;
            g.dispatch(d.pipeline(prefix + (type == GGML_Q6_K ? std::string("q6s") : type == GGML_Q8_0 ? std::string("q8s") : std::string(suffix(type)))),
                       {wb, xb, yb}, push, sizeof(push), (rows + per - 1) / per, (n + tok - 1) / tok);
            g.run();
            const auto y = download(d, yb, size_t(n) * rows);
            const size_t rb = w.size() / rows;
            std::vector<float> row(cols);
            for (uint32_t r = 0; r < rows; ++r) {
                dequantize_host(type, w.data() + r * rb, row.data(), cols);
                for (uint32_t t = 0; t < n; ++t) {
                    double ref = 0, mag = 0;
                    for (uint32_t c = 0; c < cols; ++c) { ref += double(row[c]) * x[t * cols + c]; mag += std::abs(double(row[c]) * x[t * cols + c]); }
                    expect(close(y[t * rows + r], ref, 1e-5 * mag + 1e-6), prefix + suffix(type) + " cols " + std::to_string(cols));
                }
            }
            }
        }
}

// the prompt GEMM (gemm.comp, 128 rows x 64 / 128 tokens per workgroup) and the few-row kernel (mm_small.comp) against
// the host FP64 product: every format,
// ragged row and token tails over several tiles, accumulate, and a row range bound at a byte offset (the GLU halves)
void test_gemm(vk::Device & d) {
    struct Case { uint32_t rows, cols, n; bool accumulate; uint32_t first; };
    for (uint32_t type : {GGML_F32, GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K})
        for (const Case & c : {Case{70, 256, 37, false, 0}, Case{300, 4096, 233, true, 0}, Case{32, 512, 130, false, 0},
                               Case{256, 512, 70, true, 128}}) {
            const bool split = type == GGML_Q6_K || type == GGML_Q8_0;
            if (c.first && (split || type == GGML_F32)) continue;  // row ranges: Q4_K / Q5_K (the engine's GLU buffers)
            const uint32_t total = c.first + c.rows, cols = c.cols, n = c.n;
            std::vector<unsigned char> w;
            if (type == GGML_F32) {
                const auto f = randoms(size_t(total) * cols);
                w.resize(f.size() * 4);
                std::memcpy(w.data(), f.data(), w.size());
            } else {
                w = random_rows(type, cols, total);
            }
            const size_t rb = w.size() / total;
            auto x = randoms(size_t(n) * cols);
            auto y0 = randoms(size_t(n) * c.rows);
            uint32_t sw = 0, dw = 0;
            std::vector<unsigned char> dev = w;
            if (type == GGML_Q6_K) { dev = vk::q6k_split(w.data(), size_t(total) * cols / 256); vk::q6k_regions(size_t(total) * cols / 256, sw, dw); }
            if (type == GGML_Q8_0) { dev = vk::q8_split(w.data(), size_t(total) * cols / 32); dw = vk::q8_d_word(size_t(total) * cols / 32); }
            Buffer wb = upload(d, dev.data(), dev.size()), xb = upload(d, x);
            const uint32_t push[7] = {cols, c.rows, type == GGML_F32 ? cols : words(type, cols), n, c.accumulate ? 1u : 0u, sw, dw};
            const std::string sfx = type == GGML_F32 ? "f32" : type == GGML_Q6_K ? "q6s" : type == GGML_Q8_0 ? "q8s" : suffix(type);
            std::vector<std::tuple<std::string, uint32_t, uint32_t>> kernels{{"gemm_" + sfx, 128, 128}, {"mms_" + sfx, 32, 4}, {"mms_" + sfx, 32, 4}};
            kernels.push_back({"gemm64_" + sfx, 128, 64});
            for (const auto & [kernel, bm, bn] : kernels) {
                Buffer yb = upload(d, y0);
                Graph g(d);
                g.dispatch(d.pipeline(kernel), {Arg(wb, size_t(c.first) * rb, 0), xb, yb}, push, sizeof(push), (c.rows + bm - 1) / bm,
                           (n + bn - 1) / bn);
                g.run();
                const auto y = download(d, yb, size_t(n) * c.rows);
                std::vector<float> row(cols);
                int bad = 0;
                for (uint32_t r = 0; r < c.rows; ++r) {
                    if (type == GGML_F32) std::memcpy(row.data(), w.data() + (c.first + r) * rb, cols * 4);
                    else dequantize_host(type, w.data() + (c.first + r) * rb, row.data(), cols);
                    for (uint32_t t = 0; t < n; ++t) {
                        double ref = c.accumulate ? y0[t * c.rows + r] : 0.0, mag = std::abs(ref);
                        for (uint32_t k = 0; k < cols; ++k) { ref += double(row[k]) * x[t * cols + k]; mag += std::abs(double(row[k]) * x[t * cols + k]); }
                        bad += !close(y[t * c.rows + r], ref, 1e-5 * mag + 1e-6);
                    }
                }
                expect(bad == 0, kernel + " rows " + std::to_string(c.rows) + " cols " + std::to_string(cols) + " n " + std::to_string(n) +
                                     " first " + std::to_string(c.first) + ": " + std::to_string(bad) + " wrong");
                d.release(yb);
            }
            d.release(wb); d.release(xb);
        }
}

// the prompt kernels give each token what the one-token kernels give it, applied token after token (bit for bit where
// the arithmetic is the same: conv, delta rule, RoPE, K/V store), and attention_prefill matches the reference
void test_batch_kernels(vk::Device & d) {
    const uint32_t kh = 2, vh = 4, dk = 128, dv = 128, K = 4, width = 2 * kh * dk + vh * dv, n = 9;
    auto x = randoms(size_t(n) * width, -0.3f, 0.3f), hist = randoms((K - 1) * width), w = randoms(K * width);
    auto alpha = randoms(n * vh, -3, 3), beta = randoms(n * vh, -3, 3), a = randoms(vh, -2, -0.1f), bias = randoms(vh);
    auto state = randoms(size_t(vh) * dv * dk, -0.5f, 0.5f);
    // batched
    Buffer xb = upload(d, x), hb = upload(d, hist), wb = upload(d, w), fb = d.device_buffer(x.size() * 4);
    Buffer ab = upload(d, alpha), bb = upload(d, beta), nab = upload(d, a), db = upload(d, bias), sb = upload(d, state);
    Buffer ob = d.device_buffer(size_t(n) * vh * dv * 4);
    {
        Graph g(d);
        const uint32_t cp[3] = {width, K, n};
        g.dispatch(d.pipeline("gdn_conv_batch"), {xb, hb, wb, fb}, cp, sizeof(cp), (width + 63) / 64);
        const uint32_t dp[7] = {kh, vh, dk, dv, 8, n, width};
        g.dispatch(d.pipeline("gdn_delta_batch"), {fb, ab, bb, nab, db, sb, ob}, dp, sizeof(dp), vh, dv / 8);
        g.run();
    }
    const auto f_b = download(d, fb, x.size()), o_b = download(d, ob, size_t(n) * vh * dv), s_b = download(d, sb, state.size());
    const auto h_b = download(d, hb, hist.size());
    // one token at a time
    Buffer hb1 = upload(d, hist), sb1 = upload(d, state), xt = d.device_buffer(width * 4), ft = d.device_buffer(width * 4);
    Buffer at = d.device_buffer(vh * 4), bt = d.device_buffer(vh * 4), ot = d.device_buffer(vh * dv * 4);
    for (uint32_t t = 0; t < n; ++t) {
        d.upload(xt, 0, x.data() + size_t(t) * width, width * 4);
        d.upload(at, 0, alpha.data() + t * vh, vh * 4);
        d.upload(bt, 0, beta.data() + t * vh, vh * 4);
        Graph g(d);
        const uint32_t cp[2] = {width, K};
        g.dispatch(d.pipeline("gdn_conv"), {xt, hb1, wb, ft}, cp, sizeof(cp), (width + 63) / 64);
        const uint32_t dp[5] = {kh, vh, dk, dv, 8};
        g.dispatch(d.pipeline("gdn_delta"), {ft, at, bt, nab, db, sb1, ot}, dp, sizeof(dp), vh, dv / 8);
        g.run();
        const auto f1 = download(d, ft, width), o1 = download(d, ot, vh * dv);
        expect(std::memcmp(f1.data(), f_b.data() + size_t(t) * width, width * 4) == 0, "gdn_conv_batch == gdn_conv per token");
        expect(std::memcmp(o1.data(), o_b.data() + size_t(t) * vh * dv, vh * dv * 4) == 0, "gdn_delta_batch == gdn_delta per token");
    }
    expect(download(d, sb1, state.size()) == s_b, "gdn_delta_batch state");
    expect(download(d, hb1, hist.size()) == h_b, "gdn_conv_batch history");
    // RoPE + K/V store at positions pos .. pos + n - 1, then causal attention over them
    const uint32_t heads = 4, kvh = 2, hd = 256, rot = 64, pos = 300, ctx = 400, kw = kvh * hd, nq = 5;
    auto q = randoms(size_t(nq) * heads * 2 * hd), k = randoms(size_t(nq) * kw), v = randoms(size_t(nq) * kw);
    auto kc0 = randoms(size_t(ctx) * kw), vc0 = randoms(size_t(ctx) * kw);
    std::vector<uint16_t> kch(kc0.size()), vch(vc0.size());
    for (size_t i = 0; i < kc0.size(); ++i) { kch[i] = float_to_half(kc0[i]); vch[i] = float_to_half(vc0[i]); }
    Buffer qb = upload(d, q), kb = upload(d, k), vb = upload(d, v), step = d.host_buffer(16);
    Buffer kc = upload(d, kch.data(), kch.size() * 2), vc = upload(d, vch.data(), vch.size() * 2), aob = d.device_buffer(size_t(nq) * heads * hd * 4);
    const uint32_t in[2] = {0, pos};
    std::memcpy(step.mapped, in, 8);
    {
        Graph g(d);
        struct { uint32_t heads, stride, rot; float log2_theta; uint32_t n, token_stride; } rq{heads, 2 * hd, rot, std::log2(1e7f), nq, heads * 2 * hd},
            rk{kvh, hd, rot, std::log2(1e7f), nq, kw};
        g.dispatch(d.pipeline("rope_batch"), {qb, step}, &rq, sizeof(rq), (heads * rot / 2 + 63) / 64, nq);
        g.dispatch(d.pipeline("rope_batch"), {kb, step}, &rk, sizeof(rk), (kvh * rot / 2 + 63) / 64, nq);
        const uint32_t kp[2] = {kw, nq};
        g.dispatch(d.pipeline("kv_store_batch"), {kb, vb, kc, vc, step}, kp, sizeof(kp), (kw * nq + 63) / 64);
        struct { uint32_t heads, kv_heads, hd, q_stride; float scale; } ap{heads, kvh, hd, 2 * hd, 1.f / 16.f};
        g.dispatch(d.pipeline("attention_prefill"), {qb, kc, vc, aob, step}, &ap, sizeof(ap), heads, nq);
        g.run();
    }
    // reference: the one-token kernels for each token in turn (rope, kv_store), then attention.comp per token
    Buffer kc1 = upload(d, kch.data(), kch.size() * 2), vc1 = upload(d, vch.data(), vch.size() * 2), qt = d.device_buffer(heads * 2 * hd * 4);
    Buffer kt = d.device_buffer(kw * 4), vt = d.device_buffer(kw * 4), aot = d.device_buffer(heads * hd * 4), st = d.host_buffer(16);
    const auto qrot = download(d, qb, q.size());
    const auto ao_b = download(d, aob, size_t(nq) * heads * hd);
    for (uint32_t t = 0; t < nq; ++t) {
        const uint32_t it[2] = {0, pos + t};
        std::memcpy(st.mapped, it, 8);
        d.upload(qt, 0, q.data() + size_t(t) * heads * 2 * hd, heads * 2 * hd * 4);
        d.upload(kt, 0, k.data() + size_t(t) * kw, kw * 4);
        d.upload(vt, 0, v.data() + size_t(t) * kw, kw * 4);
        Graph g(d);
        struct { uint32_t heads, stride, rot; float log2_theta; } r1{heads, 2 * hd, rot, std::log2(1e7f)}, r2{kvh, hd, rot, std::log2(1e7f)};
        g.dispatch(d.pipeline("rope"), {qt, st}, &r1, sizeof(r1), (heads * rot / 2 + 63) / 64);
        g.dispatch(d.pipeline("rope"), {kt, st}, &r2, sizeof(r2), (kvh * rot / 2 + 63) / 64);
        g.dispatch(d.pipeline("kv_store"), {kt, vt, kc1, vc1, st}, &kw, 4, (kw + 63) / 64);
        struct { uint32_t heads, kv_heads, hd, q_stride; float scale; } ap{heads, kvh, hd, 2 * hd, 1.f / 16.f};
        g.dispatch(d.pipeline("attention"), {qt, kc1, vc1, aot, st}, &ap, sizeof(ap), heads);
        g.run();
        const auto q1 = download(d, qt, heads * 2 * hd), a1 = download(d, aot, heads * hd);
        expect(std::memcmp(q1.data(), qrot.data() + size_t(t) * heads * 2 * hd, q1.size() * 4) == 0, "rope_batch == rope per token");
        for (uint32_t i = 0; i < heads * hd; ++i)
            expect(close(ao_b[size_t(t) * heads * hd + i], a1[i], 2e-5), "attention_prefill vs attention");
    }
    std::vector<uint16_t> c1(kch.size()), c2(kch.size());
    d.download(kc, 0, c1.data(), c1.size() * 2); d.download(kc1, 0, c2.data(), c2.size() * 2);
    expect(c1 == c2, "kv_store_batch K == kv_store per token");
    d.download(vc, 0, c1.data(), c1.size() * 2); d.download(vc1, 0, c2.data(), c2.size() * 2);
    expect(c1 == c2, "kv_store_batch V == kv_store per token");
}

// GPU-resident expert rows (kq_rows.comp) bit-identical to the CPU experts (cpu_kquant.cpp) on the same int8 activation,
// for every format and both shapes of the Qwen3.6 MoE (2048 -> 512 gate / up, 512 -> 2048 down), several hits per token
void test_kq_rows(vk::Device & d) {
    for (uint32_t type : {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K})
        for (uint32_t cols : {2048u, 512u}) {
            const uint32_t rows = cols == 2048 ? 96 : 300, slots = 3, nh = 2;
            const size_t rb = size_t(cpu::kq_row_bytes(type, int(cols)));
            auto pool = random_rows(type, cols, rows * slots);
            // activations: one per hit (X_PER_HIT) from the host quantiser
            std::vector<cpu::Xq> xq(nh);
            std::vector<int8_t> q(size_t(nh) * cols);
            std::vector<float> xd(size_t(nh) * cols / 256);
            std::vector<int16_t> xs(size_t(nh) * cols / 16);
            for (uint32_t h = 0; h < nh; ++h) {
                auto x = randoms(cols, -2.f, 2.f);
                cpu::quantize_x(x.data(), int(cols), xq[h]);
                std::memcpy(q.data() + h * cols, xq[h].q.data(), cols);
                std::memcpy(xd.data() + h * cols / 256, xq[h].d.data(), cols / 256 * 4);
                std::memcpy(xs.data() + h * cols / 16, xq[h].sum16.data(), cols / 16 * 2);
            }
            const uint32_t slot_of_hit[nh] = {2, 0};
            Buffer wb = upload(d, pool.data(), pool.size()), qb = upload(d, q.data(), q.size()), db = upload(d, xd), sb = upload(d, xs.data(), xs.size() * 2);
            Buffer yb = d.device_buffer(size_t(nh) * rows * 4), hb = d.host_buffer(17 * 4);
            uint32_t hits[17] = {nh, slot_of_hit[0], slot_of_hit[1]};
            std::memcpy(hb.mapped, hits, sizeof(hits));
            const uint32_t push[4] = {cols, rows, uint32_t(rb), 1};
            Graph g(d);
            g.dispatch(d.pipeline(std::string("kq_rows_") + suffix(type)), {wb, qb, yb, hb, db, sb, wb}, push, sizeof(push), (rows + 64 / (cols / 32) - 1) / (64 / (cols / 32)), 1, 8);
            g.run();
            const auto y = download(d, yb, size_t(nh) * rows);
            for (uint32_t h = 0; h < nh; ++h) {
                std::vector<float> ref(rows);
                cpu::kq_matvec(type, pool.data() + size_t(slot_of_hit[h]) * rows * rb, int(cols), xq[h], 0, int(rows), ref.data());
                expect(std::memcmp(ref.data(), y.data() + h * rows, rows * 4) == 0,
                       std::string("kq_rows ") + suffix(type) + " cols " + std::to_string(cols) + " bit-identical to the CPU expert");
            }
        }
}

// prompt chunks: resident experts' rows for many (activation, slot) pairs (kq_gemm.comp) bit-identical to kq_matvec per
// pair; ragged rows, a slot with more than 64 pairs (two tiles), pairs in any order, outputs scattered
void test_kq_gemm(vk::Device & d) {
    for (uint32_t type : {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K})
        for (uint32_t cols : {2048u, 512u}) {
            const uint32_t rows = cols == 2048 ? 136 : 200, slots = 3, acts = 50, npairs = 110;
            const size_t rb = size_t(cpu::kq_row_bytes(type, int(cols)));
            auto pool = random_rows(type, cols, rows * slots);
            std::vector<cpu::Xq> xq(acts);
            std::vector<int8_t> q(size_t(acts) * cols);
            std::vector<float> xd(size_t(acts) * cols / 256);
            std::vector<int16_t> xs(size_t(acts) * cols / 16);
            for (uint32_t a = 0; a < acts; ++a) {
                auto x = randoms(cols, -2.f, 2.f);
                cpu::quantize_x(x.data(), int(cols), xq[a]);
                std::memcpy(q.data() + a * cols, xq[a].q.data(), cols);
                std::memcpy(xd.data() + a * cols / 256, xq[a].d.data(), cols / 256 * 4);
                std::memcpy(xs.data() + a * cols / 16, xq[a].sum16.data(), cols / 16 * 2);
            }
            // pairs: slot 1 gets 80 (two tiles), slot 2 25, slot 0 5; activation and output rows shuffled
            std::vector<uint32_t> pa(npairs), po(npairs), ps(npairs);
            for (uint32_t i = 0; i < npairs; ++i) { pa[i] = uint32_t(rng() % acts); po[i] = (i * 37u) % npairs; ps[i] = i < 80 ? 1 : i < 105 ? 2 : 0; }
            std::vector<uint32_t> tiles, list;
            for (uint32_t sl = 0; sl < slots; ++sl) {
                std::vector<uint32_t> mine;
                for (uint32_t i = 0; i < npairs; ++i) if (ps[i] == sl) mine.push_back(i);
                for (size_t at = 0; at < mine.size(); at += 64) {
                    const uint32_t cnt = uint32_t(std::min<size_t>(64, mine.size() - at));
                    tiles.insert(tiles.end(), {sl, uint32_t(list.size() / 2), cnt, 0});
                    for (uint32_t k = 0; k < cnt; ++k) list.insert(list.end(), {pa[mine[at + k]], po[mine[at + k]]});
                }
            }
            Buffer wb = upload(d, pool.data(), pool.size()), qb = upload(d, q.data(), q.size()), db = upload(d, xd), sb = upload(d, xs.data(), xs.size() * 2);
            Buffer tb = upload(d, tiles.data(), tiles.size() * 4), lb = upload(d, list.data(), list.size() * 4), yb = d.device_buffer(size_t(npairs) * rows * 4);
            const uint32_t push[4] = {cols, rows, uint32_t(rb), uint32_t(rb * rows)};
            Graph g(d);
            g.dispatch(d.pipeline(std::string("kq_gemm_") + suffix(type)), {wb, qb, db, sb, tb, lb, yb}, push, sizeof(push), (rows + 63) / 64,
                       uint32_t(tiles.size() / 4));
            g.run();
            const auto y = download(d, yb, size_t(npairs) * rows);
            int bad = 0;
            for (uint32_t i = 0; i < npairs; ++i) {
                std::vector<float> ref(rows);
                cpu::kq_matvec(type, pool.data() + size_t(ps[i]) * rows * rb, int(cols), xq[pa[i]], 0, int(rows), ref.data());
                bad += std::memcmp(ref.data(), y.data() + size_t(po[i]) * rows, rows * 4) != 0;
            }
            expect(bad == 0, std::string("kq_gemm ") + suffix(type) + " cols " + std::to_string(cols) + ": " + std::to_string(bad) +
                                 " pairs not bit-identical to the CPU expert");
            for (Buffer * b : {&wb, &qb, &db, &sb, &tb, &lb, &yb}) d.release(*b);
        }
}

// moe_combine's routed sum (some experts' rows from the card, some from the CPU) equals cpu::expert_combine bit for bit
void test_moe_combine(vk::Device & d) {
    const uint32_t H = 2048, k = 8;
    auto ycpu = randoms(size_t(8) * H, -3, 3), dout = randoms(size_t(8) * H, -3, 3), sh = randoms(H), x0 = randoms(H);
    std::vector<float> logits(257, 0.f);
    logits[256] = 0.7f;
    const bool on_card[k] = {true, false, false, true, true, false, true, false};
    uint32_t sel[17] = {k};
    float * w = reinterpret_cast<float *>(sel + 9);
    std::vector<const float *> ys(k);
    for (uint32_t i = 0, hi = 0, mi = 0; i < k; ++i) {
        w[i] = uniform(0.f, 0.4f);
        sel[1 + i] = on_card[i] ? 0x100u | hi : mi;
        ys[i] = on_card[i] ? dout.data() + size_t(hi++) * H : ycpu.data() + size_t(mi++) * H;
    }
    std::vector<float> routed(H);
    cpu::expert_combine(ys.data(), w, int(k), int(H), routed.data());
    Buffer xb = upload(d, x0), cb = upload(d, ycpu), db = upload(d, dout), sb = d.host_buffer(17 * 4), shb = upload(d, sh), lb = upload(d, logits);
    std::memcpy(sb.mapped, sel, sizeof(sel));
    const uint32_t push[2] = {H, 256};
    Graph g(d);
    g.dispatch(d.pipeline("moe_combine"), {xb, cb, db, sb, shb, lb}, push, sizeof(push), H / 64);
    g.run();
    const auto x = download(d, xb, H);
    // the shader adds routed + sigmoid(logit) * shared to x; recompute that from the host's routed sum
    Buffer zb = d.device_buffer(H * 4), z8 = d.host_buffer(17 * 4);
    std::vector<float> zero(H, 0.f);
    d.upload(zb, 0, zero.data(), H * 4);
    std::memset(z8.mapped, 0, 17 * 4);
    Graph g2(d);
    g2.dispatch(d.pipeline("moe_combine"), {zb, cb, db, z8, shb, lb}, push, sizeof(push), H / 64);  // 0 experts: sigmoid * shared
    g2.run();
    const auto shared_part = download(d, zb, H);
    int bad = 0;
    for (uint32_t r = 0; r < H; ++r) {
        const float want = x0[r] + (routed[r] + shared_part[r]);
        if (std::memcmp(&want, &x[r], 4)) ++bad;
    }
    expect(bad == 0, "moe_combine routed sum bit-identical to cpu::expert_combine");
}

void test_norm(vk::Device & d) {
    const uint32_t n = 384, segs = 3;
    auto x = randoms(n * segs * 2), w = randoms(n, 0.5f, 1.5f);
    Buffer xb = upload(d, x), ob = d.device_buffer(x.size() * 4), wb = upload(d, w);
    for (uint32_t mode : {1u, 2u}) {
        struct { uint32_t n, in_stride, out_stride, mode; float eps, scale; uint32_t tok_in, tok_out; } push{n, 2 * n, n, mode, 1e-6f, 0.75f, 0, 0};
        Graph g(d);
        g.dispatch(d.pipeline("norm"), {xb, ob, wb}, &push, sizeof(push), segs);
        g.run();
        const auto o = download(d, ob, n * segs);
        for (uint32_t s = 0; s < segs; ++s) {
            double ss = 0;
            for (uint32_t i = 0; i < n; ++i) ss += double(x[2 * n * s + i]) * x[2 * n * s + i];
            const double f = 0.75 / std::sqrt((mode & 2 ? ss : ss / n) + 1e-6);
            for (uint32_t i = 0; i < n; ++i) {
                const double ref = x[2 * n * s + i] * f * (mode & 1 ? w[i] : 1.f);
                expect(close(o[n * s + i], ref, 1e-5 * std::abs(ref) + 1e-6), "norm mode " + std::to_string(mode));
            }
        }
    }
}

void test_rope_silu_argmax(vk::Device & d) {
    const uint32_t heads = 3, stride = 40, rot = 16, pos = 37;
    auto x = randoms(heads * stride);
    Buffer xb = upload(d, x), step = d.host_buffer(16);
    const uint32_t in[2] = {0, pos};
    std::memcpy(step.mapped, in, 8);
    struct { uint32_t heads, stride, rot; float log2_theta; } rp{heads, stride, rot, std::log2(10000.f)};
    {
        Graph g(d);
        g.dispatch(d.pipeline("rope"), {xb, step}, &rp, sizeof(rp), 1);
        g.run();
    }
    const auto r = download(d, xb, x.size());
    for (uint32_t h = 0; h < heads; ++h)
        for (uint32_t i = 0; i < stride; ++i) {
            double ref = x[h * stride + i];
            if (i < rot) {
                const uint32_t k = i % (rot / 2);
                const double ang = pos * std::pow(10000.0, -2.0 * k / rot);
                const double a = x[h * stride + k], b = x[h * stride + k + rot / 2];
                ref = i < rot / 2 ? a * std::cos(ang) - b * std::sin(ang) : a * std::sin(ang) + b * std::cos(ang);
            }
            expect(close(r[h * stride + i], ref, 2e-4), "rope");
        }
    const uint32_t n = 1000;
    auto g0 = randoms(n, -6, 6), u0 = randoms(n);
    Buffer gb = upload(d, g0), ub = upload(d, u0);
    {
        Graph g(d);
        g.dispatch(d.pipeline("silu_mul"), {gb, ub}, &n, 4, (n + 63) / 64);
        g.run();
    }
    const auto s = download(d, gb, n);
    for (uint32_t i = 0; i < n; ++i) expect(close(s[i], g0[i] * sigmoid(g0[i]) * u0[i], 1e-5), "silu_mul");
    for (uint32_t vocab : {1000u, 20000u, 248320u}) {
        auto l = randoms(vocab, -10, 10);
        const uint32_t a = vocab / 3, b = vocab - 2;  // a planted tie: the lower index wins
        l[a] = l[b] = 25.f;
        const uint32_t span = 8192, parts = (vocab + span - 1) / span;
        Buffer lb = upload(d, l), pv = d.device_buffer(parts * 4), pi = d.device_buffer(parts * 4), res = d.host_buffer(16);
        const uint32_t s0[3] = {vocab, span, 0}, s1[3] = {parts, 0, 1};
        Graph g(d);
        g.dispatch(d.pipeline("argmax"), {lb, pv, pi, res}, s0, sizeof(s0), parts);
        g.dispatch(d.pipeline("argmax"), {lb, pv, pi, res}, s1, sizeof(s1), 1);
        g.run();
        uint32_t got;
        std::memcpy(&got, res.mapped, 4);
        expect(got == a, "argmax vocab " + std::to_string(vocab) + " got " + std::to_string(got));
    }
}

void test_attention(vk::Device & d) {
    const uint32_t heads = 4, kvh = 2, hd = 256, ctx = 600, width = kvh * hd;
    for (uint32_t pos : {0u, 255u, 256u, 599u}) {
        auto q = randoms(heads * 2 * hd), k = randoms(ctx * width), v = randoms(ctx * width);
        std::vector<uint16_t> kh(k.size()), vh(v.size());
        for (size_t i = 0; i < k.size(); ++i) {
            kh[i] = float_to_half(k[i]); k[i] = half_to_float(kh[i]);
            vh[i] = float_to_half(v[i]); v[i] = half_to_float(vh[i]);
        }
        Buffer qb = upload(d, q), kc = upload(d, kh.data(), kh.size() * 2), vc = upload(d, vh.data(), vh.size() * 2);
        Buffer ob = d.device_buffer(heads * hd * 4), step = d.host_buffer(16);
        const uint32_t in[2] = {0, pos};
        std::memcpy(step.mapped, in, 8);
        struct { uint32_t heads, kv_heads, hd, q_stride; float scale; } push{heads, kvh, hd, 2 * hd, 1.f / 16.f};
        Graph g(d);
        g.dispatch(d.pipeline("attention"), {qb, kc, vc, ob, step}, &push, sizeof(push), heads);
        g.run();
        const auto o1 = download(d, ob, heads * hd);
        // the split-context path: chunks of 128 positions, then the merge
        const uint32_t chunks = (ctx + 127) / 128;
        Buffer part = d.device_buffer(size_t(heads) * chunks * (2 + hd) * 4);
        struct { uint32_t heads, kv_heads, hd, q_stride, chunks; float scale; } sp{heads, kvh, hd, 2 * hd, chunks, 1.f / 16.f};
        const uint32_t mp[4] = {heads, hd, 2 * hd, chunks};
        Graph g2(d);
        g2.dispatch(d.pipeline("attention_split"), {qb, kc, vc, part, step}, &sp, sizeof(sp), heads, chunks);
        g2.dispatch(d.pipeline("attention_merge"), {qb, part, ob, step}, mp, sizeof(mp), heads);
        g2.run();
        const auto o2 = download(d, ob, heads * hd);
        for (const auto * op : {&o1, &o2}) {
        const auto & o = *op;
        for (uint32_t h = 0; h < heads; ++h) {
            const uint32_t off = (h / (heads / kvh)) * hd;
            std::vector<double> sc(pos + 1);
            double m = -1e300, sum = 0;
            for (uint32_t i = 0; i <= pos; ++i) {
                double s = 0;
                for (uint32_t j = 0; j < hd; ++j) s += double(q[h * 2 * hd + j]) * k[i * width + off + j];
                sc[i] = s / 16.0; m = std::max(m, sc[i]);
            }
            for (auto & s : sc) { s = std::exp(s - m); sum += s; }
            for (uint32_t j = 0; j < hd; ++j) {
                double y = 0;
                for (uint32_t i = 0; i <= pos; ++i) y += sc[i] * v[i * width + off + j];
                y = y / sum * sigmoid(q[h * 2 * hd + hd + j]);
                expect(close(o[h * hd + j], y, 2e-5), std::string(op == &o1 ? "attention" : "attention_split") + " pos " + std::to_string(pos));
            }
        }
        }
        // kv_store writes row `pos` of both caches as FP16
        auto nk = randoms(width), nv = randoms(width);
        Buffer kb = upload(d, nk), vb = upload(d, nv);
        Graph s(d);
        s.dispatch(d.pipeline("kv_store"), {kb, vb, kc, vc, step}, &width, 4, (width + 63) / 64);
        s.run();
        std::vector<uint16_t> row(width);
        d.download(kc, size_t(pos) * width * 2, row.data(), width * 2);
        for (uint32_t i = 0; i < width; ++i) expect(row[i] == float_to_half(nk[i]), "kv_store K");
        d.download(vc, size_t(pos) * width * 2, row.data(), width * 2);
        for (uint32_t i = 0; i < width; ++i) expect(row[i] == float_to_half(nv[i]), "kv_store V");
    }
}

void test_gdn(vk::Device & d) {
    const uint32_t kh = 2, vh = 4, dk = 128, dv = 128, K = 4, width = 2 * kh * dk + vh * dv;
    // conv
    auto x = randoms(width), hist = randoms((K - 1) * width), w = randoms(K * width);
    Buffer xb = upload(d, x), hb = upload(d, hist), wb = upload(d, w), fb = d.device_buffer(width * 4);
    const uint32_t cp[2] = {width, K};
    {
        Graph g(d);
        g.dispatch(d.pipeline("gdn_conv"), {xb, hb, wb, fb}, cp, sizeof(cp), (width + 63) / 64);
        g.run();
    }
    const auto f = download(d, fb, width), h2 = download(d, hb, (K - 1) * width);
    for (uint32_t j = 0; j < width; ++j) {
        double s = double(x[j]) * w[j * K + K - 1];
        for (uint32_t t = 0; t + 1 < K; ++t) s += double(hist[t * width + j]) * w[j * K + t];
        expect(close(f[j], s * sigmoid(float(s)), 1e-5), "gdn_conv");
        for (uint32_t t = 0; t + 2 < K; ++t) expect(h2[t * width + j] == hist[(t + 1) * width + j], "gdn_conv history");
        expect(h2[(K - 2) * width + j] == x[j], "gdn_conv history last");
    }
    // delta rule
    auto ff = randoms(width, -0.2f, 0.2f), alpha = randoms(vh, -3, 3), beta = randoms(vh, -3, 3), a = randoms(vh, -2, -0.1f);
    auto bias = randoms(vh), state = randoms(size_t(vh) * dv * dk, -0.5f, 0.5f);
    Buffer fb2 = upload(d, ff), ab = upload(d, alpha), bb = upload(d, beta), nab = upload(d, a), db = upload(d, bias), sb = upload(d, state);
    Buffer ob = d.device_buffer(vh * dv * 4);
    const uint32_t dp[5] = {kh, vh, dk, dv, 8};
    {
        Graph g(d);
        g.dispatch(d.pipeline("gdn_delta"), {fb2, ab, bb, nab, db, sb, ob}, dp, sizeof(dp), vh, dv / 8);
        g.run();
    }
    const auto o = download(d, ob, vh * dv), s2 = download(d, sb, state.size());
    for (uint32_t h = 0; h < vh; ++h) {
        const double dt = alpha[h] + bias[h], sp = std::max(dt, 0.0) + std::log1p(std::exp(-std::abs(dt)));
        const double decay = std::exp(sp * a[h]), b = 1.0 / (1.0 + std::exp(-double(beta[h])));
        const float * q = ff.data() + (h % kh) * dk, * k = ff.data() + (kh + h % kh) * dk;
        for (uint32_t r = 0; r < dv; ++r) {
            std::vector<double> s(dk);
            double kd = 0, od = 0;
            for (uint32_t j = 0; j < dk; ++j) { s[j] = state[(size_t(h) * dv + r) * dk + j] * decay; kd += s[j] * k[j]; }
            const double delta = (ff[2 * kh * dk + h * dv + r] - kd) * b;
            for (uint32_t j = 0; j < dk; ++j) {
                s[j] += delta * k[j]; od += s[j] * q[j];
                expect(close(s2[(size_t(h) * dv + r) * dk + j], s[j], 1e-5), "gdn_delta state");
            }
            expect(close(o[h * dv + r], od, 1e-5), "gdn_delta out");
        }
    }
    // output norm and gate
    auto z = randoms(vh * dv, -4, 4), nw = randoms(dv, 0.5f, 1.5f);
    Buffer zb = upload(d, z), nwb = upload(d, nw);
    struct { uint32_t dv; float eps; } op{dv, 1e-6f};
    {
        Graph g(d);
        g.dispatch(d.pipeline("gdn_out"), {ob, zb, nwb}, &op, sizeof(op), vh);
        g.run();
    }
    const auto go = download(d, ob, vh * dv);
    for (uint32_t h = 0; h < vh; ++h) {
        double ss = 0;
        for (uint32_t i = 0; i < dv; ++i) ss += double(o[h * dv + i]) * o[h * dv + i];
        const double fct = 1.0 / std::sqrt(ss / dv + 1e-6);
        for (uint32_t i = 0; i < dv; ++i) {
            const double zv = z[h * dv + i], ref = o[h * dv + i] * fct * nw[i] * zv * sigmoid(float(zv));
            expect(close(go[h * dv + i], ref, 1e-5 * std::abs(ref) + 1e-6), "gdn_out");
        }
    }
}

void bench_matmul(vk::Device & d) {
    struct Case { uint32_t type, cols, rows; const char * what; };
    const uint32_t n = 128;
    for (const Case & c : {Case{GGML_Q4_K, 4096, 12288, "ffn_gate"}, Case{GGML_Q6_K, 12288, 4096, "ffn_down"}, Case{GGML_Q5_K, 4096, 8192, "attn_qkv"}}) {
        auto w = random_rows(c.type, c.cols, c.rows);
        const size_t blocks = size_t(c.rows) * c.cols / 256;
        uint32_t sw = 0, dw = 0;
        if (c.type == GGML_Q6_K) { w = vk::q6k_split(w.data(), blocks); vk::q6k_regions(blocks, sw, dw); }
        auto x = randoms(size_t(n) * c.cols);
        Buffer wb = upload(d, w.data(), w.size()), xb = upload(d, x), yb = d.device_buffer(size_t(n) * c.rows * 4);
        const uint32_t push[7] = {c.cols, c.rows, words(c.type, c.cols), n, 0, sw, dw};
        Graph g(d);
        g.timestamp(0);
        for (int i = 0; i < 5; ++i)
            g.dispatch(d.pipeline(c.type == GGML_Q6_K ? std::string("matmul_q6s") : std::string("matmul_") + suffix(c.type)), {wb, xb, yb}, push,
                       sizeof(push), (c.rows + 63) / 64, (n + 31) / 32);
        g.barrier();
        g.timestamp(1);
        g.run(); g.run();
        const auto t = d.timestamps(2);
        const double ns = double(t[1] - t[0]) * d.timestamp_ns() / 5;
        std::printf("bench matmul %-9s %s %ux%u x %u tokens: %.1f us, %.0f GFLOP/s\n", c.what, suffix(c.type), c.rows, c.cols, n, ns / 1e3,
                    2.0 * c.rows * c.cols * n / ns);
        for (const std::string pre : {"mm2_", "mm8_"}) {
            const std::string kernel = pre + (c.type == GGML_Q6_K ? std::string("q6s") : std::string(suffix(c.type)));
            const uint32_t per = pre == "mm2_" ? 128 : 64, tok = pre == "mm8_" ? 64 : 32;
            Graph g2(d);
            g2.timestamp(0);
            for (int i = 0; i < 5; ++i) g2.dispatch(d.pipeline(kernel), {wb, xb, yb}, push, sizeof(push), (c.rows + per - 1) / per, (n + tok - 1) / tok);
            g2.barrier();
            g2.timestamp(1);
            g2.run(); g2.run();
            const auto t2 = d.timestamps(2);
            const double ns2 = double(t2[1] - t2[0]) * d.timestamp_ns() / 5;
            std::printf("bench matmul %-9s %s: %.1f us, %.0f GFLOP/s\n", c.what, kernel.c_str(), ns2 / 1e3, 2.0 * c.rows * c.cols * n / ns2);
        }
        {
            const std::string kernel = c.type == GGML_Q6_K ? std::string("mmt_q6s") : std::string("mmt_") + suffix(c.type);
            Graph g2(d);
            g2.timestamp(0);
            for (int i = 0; i < 5; ++i) g2.dispatch(d.pipeline(kernel), {wb, xb, yb}, push, sizeof(push), (c.rows + 63) / 64, (n + 31) / 32);
            g2.barrier();
            g2.timestamp(1);
            g2.run(); g2.run();
            const auto t2 = d.timestamps(2);
            const double ns2 = double(t2[1] - t2[0]) * d.timestamp_ns() / 5;
            std::printf("bench matmul %-9s %s: %.1f us, %.0f GFLOP/s\n", c.what, kernel.c_str(), ns2 / 1e3, 2.0 * c.rows * c.cols * n / ns2);
        }
        if (c.type == GGML_Q4_K) {
            Graph g2(d);
            g2.timestamp(0);
            for (int i = 0; i < 5; ++i) g2.dispatch(d.pipeline("mmt64_q4_k"), {wb, xb, yb}, push, sizeof(push), (c.rows + 63) / 64, (n + 63) / 64);
            g2.barrier();
            g2.timestamp(1);
            g2.run(); g2.run();
            const auto t2 = d.timestamps(2);
            const double ns2 = double(t2[1] - t2[0]) * d.timestamp_ns() / 5;
            std::printf("bench matmul %-9s mmt64_q4_k: %.1f us, %.0f GFLOP/s\n", c.what, ns2 / 1e3, 2.0 * c.rows * c.cols * n / ns2);
        }
        if (c.type == GGML_Q4_K)
            for (const auto & [kernel, bm, bn] : std::vector<std::tuple<std::string, uint32_t, uint32_t>>{{"mmt64r8_q4_k", 128, 64}, {"mmt32r8_q4_k", 128, 32}}) {
                Graph g2(d);
                g2.timestamp(0);
                for (int i = 0; i < 5; ++i) g2.dispatch(d.pipeline(kernel), {wb, xb, yb}, push, sizeof(push), (c.rows + bm - 1) / bm, (n + bn - 1) / bn);
                g2.barrier();
                g2.timestamp(1);
                g2.run(); g2.run();
                const auto t2 = d.timestamps(2);
                const double ns2 = double(t2[1] - t2[0]) * d.timestamp_ns() / 5;
                std::printf("bench matmul %-9s %s: %.1f us, %.0f GFLOP/s\n", c.what, kernel.c_str(), ns2 / 1e3, 2.0 * c.rows * c.cols * n / ns2);
            }
        if (c.type == GGML_Q4_K)
            for (const auto & [kernel, mr, tok] : std::vector<std::tuple<std::string, uint32_t, uint32_t>>{
                     {"mm_q4_k_m2t32", 2, 32}, {"mm_q4_k_nox", 2, 32}, {"mm_q4_k_fc2t32", 2, 32}, {"mm_q4_k_fc2t16", 2, 16}, {"mm_q4_k_fc4t16", 4, 16}, {"mm_q4_k_fc1t32", 1, 32}, {"mm_q4_k_s1t32", 1, 32}, {"mm_q4_k_s2t32", 2, 32}, {"mm_q4_k_s4t32", 4, 32},
                     {"mm_q4_k_s2t64", 2, 64}}) {
                Graph g2(d);
                g2.timestamp(0);
                for (int i = 0; i < 5; ++i)
                    g2.dispatch(d.pipeline(kernel), {wb, xb, yb}, push, sizeof(push), (c.rows + 64 * mr - 1) / (64 * mr), (n + tok - 1) / tok);
                g2.barrier();
                g2.timestamp(1);
                g2.run(); g2.run();
                const auto t2 = d.timestamps(2);
                const double ns2 = double(t2[1] - t2[0]) * d.timestamp_ns() / 5;
                std::printf("bench matmul %-9s %s: %.1f us, %.0f GFLOP/s\n", c.what, kernel.c_str(), ns2 / 1e3, 2.0 * c.rows * c.cols * n / ns2);
            }
        d.release(wb); d.release(xb); d.release(yb);
    }
}

void bench_gemm(vk::Device & d, const std::string & only = "") {
    struct Case { uint32_t type, cols, rows; const char * what; };
    for (uint32_t n : {24u, 48u, 128u, 512u})
    for (const Case & c : {Case{GGML_Q4_K, 4096, 12288, "ffn_gate"}, Case{GGML_Q4_K, 12288, 4096, "ffn_down4"}, Case{GGML_Q6_K, 12288, 4096, "ffn_down"},
                           Case{GGML_Q5_K, 4096, 8192, "attn_qkv"}, Case{GGML_Q8_0, 2048, 8192, "qkv_35b"}, Case{GGML_Q8_0, 2080, 8192, "q8_2080"}, Case{GGML_Q8_0, 4096, 8192, "q8_4096"},
                           Case{GGML_Q6_K, 4096, 12288, "q6_4096"}, Case{GGML_Q8_0, 4096, 32, "ssm_alpha"}}) {
        auto w = random_rows(c.type, c.cols, c.rows);
        const size_t blocks = size_t(c.rows) * c.cols / 256;
        uint32_t sw = 0, dw = 0;
        if (c.type == GGML_Q6_K) { w = vk::q6k_split(w.data(), blocks); vk::q6k_regions(blocks, sw, dw); }
        if (c.type == GGML_Q8_0) { w = vk::q8_split(w.data(), size_t(c.rows) * c.cols / 32); dw = vk::q8_d_word(size_t(c.rows) * c.cols / 32); }
        auto x = randoms(size_t(n) * c.cols);
        Buffer wb = upload(d, w.data(), w.size()), xb = upload(d, x), yb = d.device_buffer(size_t(n) * c.rows * 4);
        const uint32_t push[7] = {c.cols, c.rows, words(c.type, c.cols), n, 0, sw, dw};
        const std::string sfx = c.type == GGML_Q6_K ? "q6s" : c.type == GGML_Q8_0 ? "q8s" : suffix(c.type);
        std::vector<std::tuple<std::string, uint32_t, uint32_t>> kernels{{"gemm_" + sfx, 128, 128}, {"mms_" + sfx, 32, 4},
                                                                         {(c.type == GGML_Q6_K ? "mm8_" : "mm2_") + sfx, c.type == GGML_Q6_K ? 64u : 128u, c.type == GGML_Q6_K ? 64u : 32u}};
        kernels.push_back({"gemm64_" + sfx, 128, 64});
        kernels.push_back({"mms_" + sfx, 32, 4});
        if (c.type == GGML_Q6_K) kernels.push_back({"mm2_q6s", 128, 32});
        for (const char * v : {"_a2", "_noload", "_s37", "_s7x4", "_s15x9", "_nox"}) {
            const std::string k = "gemm_" + sfx + v;
            if (vk::find_shader(k)) kernels.push_back({k, 128, 128});
        }
        for (const auto & [kernel, bm, bn] : kernels) {
            if (!only.empty() && kernel != only) continue;
            Graph g(d);
            g.timestamp(0);
            for (int i = 0; i < 5; ++i) g.dispatch(d.pipeline(kernel), {wb, xb, yb}, push, sizeof(push), (c.rows + bm - 1) / bm, (n + bn - 1) / bn);
            g.barrier();
            g.timestamp(1);
            g.run(); g.run();
            const auto t = d.timestamps(2);
            const double ns = double(t[1] - t[0]) * d.timestamp_ns() / 5;
            std::printf("bench gemm %-9s %ux%u x %u tokens %-18s: %8.1f us, %5.0f GFLOP/s\n", c.what, c.rows, c.cols, n, kernel.c_str(), ns / 1e3,
                        2.0 * c.rows * c.cols * n / ns);
        }
        d.release(wb); d.release(xb); d.release(yb);
    }
}

void bench_kq_rows(vk::Device & d) {
    struct Case { uint32_t type, cols, rows; const char * what; };
    for (const Case & c : {Case{GGML_Q4_K, 2048, 1024, "gate+up"}, Case{GGML_Q5_K, 512, 2048, "down"}, Case{GGML_Q6_K, 512, 2048, "down6"}}) {
        const uint32_t slots = 8, nh = 6;
        auto pool = random_rows(c.type, c.cols, c.rows * slots);
        std::vector<int8_t> q(size_t(8) * c.cols, 3);
        std::vector<float> xd(size_t(8) * c.cols / 256, 0.01f);
        std::vector<int16_t> xs(size_t(8) * c.cols / 16, 7);
        Buffer wb = upload(d, pool.data(), pool.size()), qb = upload(d, q.data(), q.size()), db = upload(d, xd), sb = upload(d, xs.data(), xs.size() * 2);
        Buffer yb = d.device_buffer(size_t(8) * c.rows * 4), hb = d.host_buffer(17 * 4);
        uint32_t hits[17] = {nh, 0, 1, 2, 3, 4, 5};
        std::memcpy(hb.mapped, hits, sizeof(hits));
        const uint32_t push[4] = {c.cols, c.rows, uint32_t(cpu::kq_row_bytes(c.type, int(c.cols))), 1};
        const uint32_t per = 64 / (c.cols / 32);
        Graph g(d);
        g.timestamp(0);
        for (int i = 0; i < 10; ++i)
            g.dispatch(d.pipeline(std::string("kq_rows_") + suffix(c.type)), {wb, qb, yb, hb, db, sb, wb}, push, sizeof(push), (c.rows + per - 1) / per, 1, 8);
        g.barrier();
        g.timestamp(1);
        g.run(); g.run();
        const auto t = d.timestamps(2);
        const double ns = double(t[1] - t[0]) * d.timestamp_ns() / 10;
        const double bytes = double(nh) * c.rows * cpu::kq_row_bytes(c.type, int(c.cols));
        std::printf("bench kq_rows %-8s %s %ux%u x %u experts: %.1f us, %.1f GB/s\n", c.what, suffix(c.type), c.rows, c.cols, nh, ns / 1e3, bytes / ns);
    }
}

// kq_gemm on a 35B prompt chunk's resident share: 63 slots x 59 pairs (gate+up 1024 x 2048 Q4_K, down 2048 x 512 Q5_K / Q6_K)
void bench_kq_gemm(vk::Device & d) {
    struct Case { uint32_t type, cols, rows; const char * what; };
    for (const Case & c : {Case{GGML_Q4_K, 2048, 1024, "gate+up"}, Case{GGML_Q5_K, 512, 2048, "down"}, Case{GGML_Q6_K, 512, 2048, "down"}}) {
        const uint32_t slots = 63, per = 59, npairs = slots * per, acts = 488;
        const size_t rb = size_t(cpu::kq_row_bytes(c.type, int(c.cols)));
        auto pool = random_rows(c.type, c.cols, c.rows * slots);
        std::vector<int8_t> q(size_t(acts) * c.cols, 3);
        std::vector<float> xd(size_t(acts) * c.cols / 256, 0.01f);
        std::vector<int16_t> xs(size_t(acts) * c.cols / 16, 5);
        std::vector<uint32_t> tiles, list;
        for (uint32_t sl = 0; sl < slots; ++sl) {
            tiles.insert(tiles.end(), {sl, uint32_t(list.size() / 2), per, 0});
            for (uint32_t k = 0; k < per; ++k) list.insert(list.end(), {uint32_t(rng() % acts), sl * per + k});
        }
        Buffer wb = upload(d, pool.data(), pool.size()), qb = upload(d, q.data(), q.size()), db = upload(d, xd), sb = upload(d, xs.data(), xs.size() * 2);
        Buffer tb = upload(d, tiles.data(), tiles.size() * 4), lb = upload(d, list.data(), list.size() * 4), yb = d.device_buffer(size_t(npairs) * c.rows * 4);
        const uint32_t push[4] = {c.cols, c.rows, uint32_t(rb), uint32_t(rb * c.rows)};
        Graph g(d);
        g.timestamp(0);
        for (int i = 0; i < 5; ++i)
            g.dispatch(d.pipeline(std::string("kq_gemm_") + suffix(c.type)), {wb, qb, db, sb, tb, lb, yb}, push, sizeof(push), (c.rows + 63) / 64, slots);
        g.barrier();
        g.timestamp(1);
        g.run(); g.run();
        const auto t = d.timestamps(2);
        const double ns = double(t[1] - t[0]) * d.timestamp_ns() / 5;
        std::printf("bench kq_gemm %-8s %s %ux%u x %u pairs: %.1f us, %.0f GMAC/s\n", c.what, suffix(c.type), c.rows, c.cols, npairs, ns / 1e3,
                    double(c.rows) * c.cols * npairs / ns);
        for (Buffer * b : {&wb, &qb, &db, &sb, &tb, &lb, &yb}) d.release(*b);
    }
}

void bench(vk::Device & d) {
    struct Case { uint32_t type, cols, rows; const char * what; };
    for (const Case & c : {Case{GGML_Q4_K, 4096, 12288, "ffn_gate"}, Case{GGML_Q6_K, 12288, 4096, "ffn_down"},
                           Case{GGML_Q4_K, 12288, 4096, "ffn_down"}, Case{GGML_Q5_K, 4096, 4096, "ssm_out"},
                           Case{GGML_Q4_K, 4096, 4096, "attn_gate"},
                           Case{GGML_Q5_K, 4096, 8192, "attn_qkv"}, Case{GGML_Q8_0, 4096, 32, "ssm_alpha"}, Case{GGML_Q8_0, 2048, 8192, "35b_qkv"},
                           Case{GGML_Q6_K, 4096, 248320, "output"}}) {
        auto w = random_rows(c.type, c.cols, c.rows);
        auto x = randoms(c.cols);
        Buffer wb = upload(d, w.data(), w.size()), xb = upload(d, x), yb = d.device_buffer(c.rows * 4);
        const int reps = c.rows > 100000 ? 10 : 50;
        std::vector<std::pair<std::string, int>> kernels{{std::string("matvec_") + suffix(c.type), 1}};
        if (c.type == GGML_Q4_K || c.type == GGML_Q5_K)
            for (int r : {1, 2, 4, 8}) kernels.push_back({std::string("mvk_") + suffix(c.type) + "_r" + std::to_string(r), r});
        if (c.type == GGML_Q6_K)
            for (int r : {1, 2, 4, 8}) kernels.push_back({"mvq6_r" + std::to_string(r), r});
        if (c.type == GGML_Q8_0)
            for (int r : {1, 2, 4}) kernels.push_back({"mvq8_r" + std::to_string(r), r});
        const size_t blocks = size_t(c.rows) * c.cols / 256;
        const auto split = c.type == GGML_Q6_K ? vk::q6k_split(w.data(), blocks)
                           : c.type == GGML_Q8_0 ? vk::q8_split(w.data(), size_t(c.rows) * c.cols / 32) : std::vector<unsigned char>(4);
        Buffer sb = upload(d, split.data(), split.size());
        for (const auto & [kernel, per] : kernels) {
            Graph g(d);
            const uint32_t push[4] = {c.cols, c.rows, words(c.type, c.cols), 0};
            const uint32_t groups = (c.rows + per - 1) / per;
            const uint32_t gx = groups <= 65535 ? groups : 32768, gy = (groups + gx - 1) / gx;
            g.timestamp(0);
            for (int i = 0; i < reps; ++i) {
                if (kernel.rfind("mvq6", 0) == 0) {
                    uint32_t q6[5] = {c.cols, c.rows, 0, 0, 0};
                    vk::q6k_regions(blocks, q6[2], q6[3]);
                    g.dispatch(d.pipeline(kernel), {sb, xb, yb, sb}, q6, sizeof(q6), gx, gy);
                } else if (kernel.rfind("mvq8", 0) == 0) {
                    const uint32_t q8[4] = {c.cols, c.rows, vk::q8_d_word(size_t(c.rows) * c.cols / 32), 0};
                    g.dispatch(d.pipeline(kernel), {sb, xb, yb, sb}, q8, sizeof(q8), gx, gy);
                } else if (kernel[1] == 'v') g.dispatch(d.pipeline(kernel), {wb, xb, yb, wb}, push, sizeof(push), gx, gy);
                else g.dispatch(d.pipeline(kernel), {wb, xb, yb}, push, sizeof(push), gx, gy);
            }
            g.barrier();
            g.timestamp(1);
            g.run(); g.run();
            const auto t = d.timestamps(2);
            const double ns = double(t[1] - t[0]) * d.timestamp_ns() / reps;
            std::printf("bench %-9s %-12s %ux%u: %.1f us, %.1f GB/s\n", c.what, kernel.c_str(), c.rows, c.cols, ns / 1e3, w.size() / ns);
        }
        d.release(wb); d.release(xb); d.release(yb); d.release(sb);
    }
}
}  // namespace

int main(int argc, char ** argv) {
    std::unique_ptr<vk::Device> d;
    try {
        d = std::make_unique<vk::Device>();
    } catch (const std::exception & e) {
        std::cout << "SKIP: " << e.what() << '\n';
        return 77;
    }
    std::cout << "device: " << d->name() << " subgroup " << d->subgroup() << '\n';
    try {
        if (argc > 1 && std::string(argv[1]) == "--bench") { bench(*d); bench_matmul(*d); return 0; }
        if (argc > 1 && std::string(argv[1]) == "--bench-matmul") { bench_matmul(*d); return 0; }
        if (argc > 1 && std::string(argv[1]) == "--bench-gemm") { bench_gemm(*d, argc > 2 ? argv[2] : ""); return 0; }
        if (argc > 1 && std::string(argv[1]) == "--bench-experts") { bench_kq_rows(*d); bench_kq_gemm(*d); return 0; }
        test_matvec(*d);
        test_glu(*d);
        test_kq_rows(*d);
        test_moe_combine(*d);
        test_matmul(*d);
        test_gemm(*d);
        test_kq_gemm(*d);
        test_batch_kernels(*d);
        test_norm(*d);
        test_rope_silu_argmax(*d);
        test_attention(*d);
        test_gdn(*d);
    } catch (const std::exception & e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAILED " + std::to_string(failures) : std::string("PASS")) << '\n';
    return failures ? 1 : 0;
}
