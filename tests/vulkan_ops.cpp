// Vulkan backend kernel oracles: every shader against a host FP32 / FP64 reference on random inputs. Exit 77 (skipped)
// when the machine has no Vulkan GPU. --bench: matvec bandwidth on decode-sized matrices.
#include "engine_vulkan.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include "models/inkling2/loop/inkling2_gguf.hpp"
#include "models/qwen/qwen4exp/qwen4exp.hpp"
#include "vk_device.hpp"
#include "vk_layout.hpp"
#include "vk_shaders.hpp"
#include "vk_iq.hpp"
#include "cpu_kquant.hpp"
#include "cpu_moe.hpp"
#include "inkling_situ.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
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

void test_inkling_projections(vk::Device & d, const std::string & path) {
    auto file = gguf_open(path);
    inkling2_gguf_adapt(file, InklingExpertLayout::gguf_rows);
    for (const char * name : {"blk.0.attn_q.weight", "blk.0.attn_sink.weight"}) {
        const auto & matrix = file.tensors.at(name);
        const uint32_t cols = matrix.ne.at(0), rows = matrix.ne.at(1);
        if (matrix.type != GGML_Q8_0 && matrix.type != GGML_BF16) throw std::runtime_error(name);
        const auto packed = file.read(matrix);
        const auto x = randoms(cols);
        auto w = upload(d, packed.data(), packed.size()), input = upload(d, x), out = d.device_buffer(rows * 4);
        const bool bf16 = matrix.type == GGML_BF16;
        const uint32_t push[] = {cols, rows, bf16 ? cols : words(matrix.type, cols), 0};
        Graph graph(d);
        graph.dispatch(d.pipeline(bf16 ? "matvec_bf16" : "matvec_q8_0"), {w, input, out}, push, sizeof(push), rows);
        graph.run();
        auto result = download(d, out, rows);
        std::vector<float> row(cols);
        double worst = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            dequantize_host(matrix.type, packed.data() + r * (packed.size() / rows), row.data(), cols);
            double ref = 0, mag = 0;
            for (uint32_t c = 0; c < cols; ++c) {
                const double product = double(row[c]) * x[c];
                ref += product;
                mag += std::abs(product);
            }
            worst = std::max(worst, std::abs(result[r] - ref) / (mag + 1e-12));
            expect(close(result[r], ref, 1e-5 * mag + 1e-7), name);
        }
        std::printf("%s rows=%u cols=%u max normalized error %.3g\n", name, rows, cols, worst);
    }
}

void test_inkling_batch_projections(vk::Device & d) {
    constexpr uint32_t cols = 2304, rows = 137, count = 4;
    const auto x = randoms(cols * count);
    const auto input = upload(d, x);
    const auto result = d.device_buffer(rows * count * sizeof(float));
    auto single_input = d.device_buffer(cols * sizeof(float));
    const auto single_result = d.device_buffer(rows * sizeof(float));
    for (uint32_t type : {GGML_Q8_0, GGML_F32, GGML_BF16}) {
        const bool q8 = type == GGML_Q8_0;
        std::vector<unsigned char> bytes;
        if (q8) {
            const auto packed = random_rows(type, cols, rows);
            bytes = vk::q8_split(packed.data(), size_t(cols) * rows / 32);
        } else {
            const auto values = randoms(size_t(cols) * rows, -0.5f, 0.5f);
            bytes.resize(values.size() * (type == GGML_F32 ? 4 : 2));
            if (type == GGML_F32) std::memcpy(bytes.data(), values.data(), bytes.size());
            else for (size_t i = 0; i < values.size(); ++i) {
                const uint16_t bf16 = uint16_t(std::bit_cast<uint32_t>(values[i]) >> 16u);
                std::memcpy(bytes.data() + 2 * i, &bf16, 2);
            }
        }
        const auto weight = upload(d, bytes.data(), bytes.size());
        const char * scalar = q8 ? "mvq8_r2" : type == GGML_F32 ? "matvec_f32" : "matvec_bf16";
        const uint32_t push[] = {cols, rows, q8 ? vk::q8_d_word(size_t(cols) * rows / 32) : cols, 0};
        const uint32_t groups = q8 ? (rows + 1) / 2 : rows;
        const auto dispatch = [&](Graph & graph, const std::string & kernel, const Buffer & in, const Buffer & out) {
            if (q8) graph.dispatch(d.pipeline(kernel), {weight, in, out, weight}, push, sizeof(push), groups);
            else graph.dispatch(d.pipeline(kernel), {weight, in, out}, push, sizeof(push), groups);
        };
        Graph batch(d), one(d);
        dispatch(batch, std::string(scalar) + "_q4", input, result);
        dispatch(one, scalar, single_input, single_result);
        batch.run();
        const auto combined = download(d, result, rows * count);
        for (uint32_t t = 0; t < count; ++t) {
            d.upload(single_input, 0, x.data() + t * cols, cols * sizeof(float));
            one.run();
            const auto expected = download(d, single_result, rows);
            expect(std::memcmp(combined.data() + t * rows, expected.data(), rows * sizeof(float)) == 0,
                   "Inkling batch projection matches type " + std::to_string(type));
        }
    }
}

void test_inkling_kv_checkpoints(vk::Device & d) {
    constexpr uint32_t width = 128, ring = 8, count = 4, start = 6;
    constexpr size_t history_cells = 6 * width;
    const auto k = randoms(count * width), v = randoms(count * width);
    const auto w = upload(d, randoms(2 * width * 4, -0.2f, 0.2f));
    const auto current = randoms(history_cells);
    const auto dyn_values = randoms(count * 8, -0.2f, 0.2f);
    const auto batch_k = upload(d, k), batch_v = upload(d, v), batch_dyn = upload(d, dyn_values);
    auto history = d.device_buffer(count * history_cells * sizeof(float));
    auto one_history = upload(d, current);
    auto keys = d.device_buffer(ring * width * sizeof(uint16_t));
    auto values = d.device_buffer(ring * width * sizeof(uint16_t));
    auto one_keys = d.device_buffer(ring * width * sizeof(uint16_t));
    auto one_values = d.device_buffer(ring * width * sizeof(uint16_t));
    const std::vector<uint16_t> zero(ring * width);
    for (auto * buffer : {&keys, &values, &one_keys, &one_values})
        d.upload(*buffer, 0, zero.data(), zero.size() * sizeof(uint16_t));
    d.upload(history, 0, current.data(), current.size() * sizeof(float));
    auto one_k = d.device_buffer(width * sizeof(float)), one_v = d.device_buffer(width * sizeof(float));
    auto one_dyn = d.device_buffer(8 * sizeof(float));
    auto step = d.host_buffer(2 * sizeof(uint32_t));
    const struct { uint32_t width, ring, full; float clip, eps; } push{width, ring, 1, 3.f, 1e-6f};
    Graph batch(d), single(d);
    batch.dispatch(d.pipeline("inkling_kv_update_q4"),
        {batch_k, batch_v, w, history, keys, values, step, batch_dyn}, &push, sizeof(push), 1, 2);
    single.dispatch(d.pipeline("inkling_kv_update"),
        {one_k, one_v, w, one_history, one_keys, one_values, step, one_dyn}, &push, sizeof(push), 1, 2);
    auto * position = static_cast<uint32_t *>(step.mapped) + 1;
    *position = start;
    batch.run();
    std::vector<float> ref(history_cells), got(history_cells);
    for (uint32_t t = 0; t < count; ++t) {
        *position = start + t;
        d.upload(one_k, 0, k.data() + t * width, width * sizeof(float));
        d.upload(one_v, 0, v.data() + t * width, width * sizeof(float));
        d.upload(one_dyn, 0, dyn_values.data() + t * 8, 8 * sizeof(float));
        single.run();
        d.download(one_history, 0, ref.data(), history_cells * sizeof(float));
        const size_t slot = t + 1 < count ? t + 1 : 0;
        d.download(history, slot * history_cells * sizeof(float), got.data(), history_cells * sizeof(float));
        expect(std::memcmp(ref.data(), got.data(), history_cells * sizeof(float)) == 0,
               "Inkling KV convolution checkpoint " + std::to_string(t + 1));
    }
    for (const auto & pair : {std::pair{&keys, &one_keys}, std::pair{&values, &one_values}}) {
        std::vector<uint16_t> full(ring * width), serial(full.size());
        d.download(*pair.first, 0, full.data(), full.size() * sizeof(uint16_t));
        d.download(*pair.second, 0, serial.data(), serial.size() * sizeof(uint16_t));
        expect(full == serial, "Inkling four-token KV ring matches serial across wrap");
    }
}

void test_bf16_matvec(vk::Device & d) {
    constexpr uint32_t rows = 7, cols = 2304;
    std::vector<uint16_t> weights(rows * cols);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = uint16_t(0x3e00u + ((i * 73u) % 512u) + ((i & 2u) ? 0x8000u : 0u));
    auto x = randoms(cols);
    Buffer wb = upload(d, weights.data(), weights.size() * 2), xb = upload(d, x);
    Buffer yb = upload(d, std::vector<float>(rows, 0.5f));
    for (uint32_t accumulate : {0u, 1u}) {
        Graph graph(d);
        const uint32_t push[] = {cols, rows, cols, accumulate};
        graph.dispatch(d.pipeline("matvec_bf16"), {wb, xb, yb}, push, sizeof(push), rows);
        graph.run();
        auto y = download(d, yb, rows);
        for (uint32_t r = 0; r < rows; ++r) {
            std::vector<float> row(cols);
            dequantize_host(GGML_BF16, weights.data() + r * cols, row.data(), cols);
            double ref = 0, magnitude = 0;
            for (uint32_t c = 0; c < cols; ++c) {
                double product = double(row[c]) * x[c];
                ref += product;
                magnitude += std::abs(product);
            }
            expect(close(y[r], (1 + accumulate) * ref, 2e-5 * magnitude), "BF16 matvec row " + std::to_string(r));
        }
    }
}

// IQ matvec (shaders/iq.glsl through quant.glsl) vs dequantize_host on random blocks whose FP16 scale is fixed at 0.01
// (random bits there give inf / NaN): every IQ type the GSQ-RCO Qwen4 files use, odd and even block counts
void test_iq_matvec(vk::Device & d) {
    const auto tables = vk::iq_tables();
    Buffer tb = upload(d, tables.data(), tables.size() * 4);
    std::mt19937 rng(7);
    for (uint32_t type : {GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ3_S, GGML_IQ1_S, GGML_IQ1_M, GGML_IQ4_XS})
        for (uint32_t cols : {256u, 512u, 2048u}) {
            const uint32_t rows = 5, bb = vk::iq_block_bytes(type), blocks = rows * cols / 256;
            std::vector<unsigned char> w(size_t(blocks) * bb + 4);
            for (auto & b : w) b = uint8_t(rng());
            const uint16_t h = 0x211f;  // 0.01
            for (uint32_t k = 0; k < blocks; ++k) {
                unsigned char * blk = w.data() + size_t(k) * bb;
                if (type == GGML_IQ1_M)
                    for (int s = 0; s < 4; ++s) { blk[49 + 2 * s] = uint8_t((blk[49 + 2 * s] & 0x0f) | (((h >> (4 * s)) & 0xf) << 4)); }
                else std::memcpy(blk, &h, 2);
            }
            auto x = randoms(cols);
            Buffer wb = upload(d, w.data(), w.size()), xb = upload(d, x), yb = d.device_buffer(rows * 4);
            const std::string kernel = "matvec_" + vk::iq_suffix(type);
            Graph g(d);
            const uint32_t push[4] = {cols, rows, cols / 256 * bb / 2, 0};
            g.dispatch(d.pipeline(kernel), {wb, xb, yb, tb}, push, sizeof(push), rows);
            g.run();
            const auto y = download(d, yb, rows);
            std::vector<float> row(cols);
            double worst = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                dequantize_host(type, w.data() + size_t(r) * (cols / 256) * bb, row.data(), cols);
                double ref = 0, mag = 0;
                for (uint32_t c = 0; c < cols; ++c) { ref += double(row[c]) * x[c]; mag += std::abs(double(row[c]) * x[c]); }
                worst = std::max(worst, std::abs(y[r] - ref) / (mag + 1e-12));
                expect(close(y[r], ref, 1e-5 * mag + 1e-6), kernel + " cols " + std::to_string(cols) + " row " + std::to_string(r));
            }
            std::cout << kernel << " cols=" << cols << " max_rel=" << worst << '\n';
            if (type == GGML_IQ4_XS) {
                for (uint32_t per : {2u, 4u}) {
                    Buffer y4 = d.device_buffer(rows * 4);
                    Graph g4(d);
                    const uint32_t p4[4] = {cols, rows, cols / 256 * bb / 4, 0};
                    g4.dispatch(d.pipeline("mviq4_r" + std::to_string(per)), {wb, xb, y4}, p4, sizeof(p4), (rows + per - 1) / per);
                    g4.run();
                    const auto yv = download(d, y4, rows);
                    double w4 = 0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        dequantize_host(type, w.data() + size_t(r) * (cols / 256) * bb, row.data(), cols);
                        double ref = 0, mag = 0;
                        for (uint32_t c = 0; c < cols; ++c) { ref += double(row[c]) * x[c]; mag += std::abs(double(row[c]) * x[c]); }
                        w4 = std::max(w4, std::abs(yv[r] - ref) / (mag + 1e-12));
                        expect(close(yv[r], ref, 1e-5 * mag + 1e-6), "mviq4_r" + std::to_string(per));
                    }
                    std::cout << "mviq4_r" << per << " cols=" << cols << " max_rel=" << w4 << '\n';
                }
            }
        }
}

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
    for (uint32_t type : {GGML_F32, GGML_BF16, GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_IQ4_XS})
        for (const Case & c : {Case{70, 256, 37, false, 0}, Case{300, 4096, 233, true, 0}, Case{32, 512, 130, false, 0},
                               Case{36, 8192, 128, false, 0}, Case{256, 512, 70, true, 128}}) {
            const bool split = type == GGML_Q6_K || type == GGML_Q8_0;
            if (c.first && (split || type == GGML_F32 || type == GGML_BF16 || type == GGML_IQ4_XS)) continue;  // row ranges: Q4_K / Q5_K
            if (c.cols == 8192 && type != GGML_BF16 && type != GGML_F32) continue;  // multi-pass mm_small (hc_down shape)
            const uint32_t total = c.first + c.rows, cols = c.cols, n = c.n;
            std::vector<unsigned char> w;
            if (type == GGML_F32) {
                const auto f = randoms(size_t(total) * cols);
                w.resize(f.size() * 4);
                std::memcpy(w.data(), f.data(), w.size());
            } else if (type == GGML_BF16) {
                const auto f = randoms(size_t(total) * cols);
                w.resize(f.size() * 2);
                for (size_t i = 0; i < f.size(); ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, &f[i], 4);
                    const uint16_t b16 = uint16_t(bits >> 16);
                    std::memcpy(&w[i * 2], &b16, 2);
                }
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
            const uint32_t rw = type == GGML_F32 || type == GGML_BF16 ? cols : type == GGML_IQ4_XS ? (cols / 256 * 34) : words(type, cols);
            const uint32_t push[7] = {cols, c.rows, rw, n, c.accumulate ? 1u : 0u, sw, dw};
            const std::string sfx = type == GGML_F32 ? "f32" : type == GGML_BF16 ? "bf16" : type == GGML_IQ4_XS ? "iq4_xs"
                                    : type == GGML_Q6_K ? "q6s" : type == GGML_Q8_0 ? "q8s" : suffix(type);
            std::vector<std::tuple<std::string, uint32_t, uint32_t>> kernels{{"gemm_" + sfx, 128, 128}, {"gemm64_" + sfx, 128, 64}};
            if (type != GGML_IQ4_XS) kernels.push_back({"mms_" + sfx, 32, 4});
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
// the card's SiTU + int8 requantization equals situ::activate (the CPU path of a non-resident expert) bit for bit, on
// random rows with extremes, both activation block sizes and a short last block (ff 1152 = 4.5 x 256)
void test_inkling_activation_blocks(vk::Device & d) {
    constexpr uint32_t cols = 1152, nh = 3;
    const float gc = 4.f, uc = 25.f;
    std::normal_distribution<float> nd(0.f, 3.f);
    std::vector<float> gu(size_t(2) * nh * cols);
    std::uniform_real_distribution<float> mag(-3.f, 2.3f);  // |x| from 1e-3 to 200, both signs
    for (size_t i = 0; i < gu.size(); ++i) gu[i] = (i % 2 ? nd(rng) : std::copysign(std::pow(10.f, mag(rng)), nd(rng)));
    const float extremes[] = {0.f, -0.f, 1e-30f, -1e-30f, 1e-8f, 40.f, -40.f, 90.f, -90.f, 300.f, -300.f, 1e6f, -1e6f};
    for (size_t i = 0; i < std::size(extremes); ++i) { gu[i * 7] = extremes[i]; gu[cols + i * 11] = extremes[i]; }
    for (uint32_t i = 0; i < cols; ++i) gu[size_t(2) * 2 * cols + i] = 0.f;  // hit 2: an all-zero gate (scale 0)
    struct { uint32_t count, slots[8]; float factors[16]; } hits{nh, {}, {1.f, 1.f, 0.37f, 2.5f, 1.f, 1.f}};
    auto gate = upload(d, gu), selected = upload(d, &hits, sizeof(hits));
    for (uint32_t block : {32u, 256u}) {
        const uint32_t blocks = (cols + block - 1) / block;
        std::vector<float> scales(size_t(nh) * blocks + 1, -1.f);
        std::vector<int8_t> quantized(size_t(nh) * cols + 4, -128);
        auto scale_buffer = upload(d, scales);
        auto output = upload(d, quantized.data(), quantized.size());
        const struct { uint32_t cols, block; float gate, up, inv_gate, inv_up; } push{cols, block, gc, uc, 1.f / gc, 1.f / uc};
        Graph graph(d);
        graph.dispatch(d.pipeline("inkling_expert_activate"), {gate, selected, output, scale_buffer}, &push, sizeof(push), (cols + 255) / 256, nh);
        graph.run();
        d.download(output, 0, quantized.data(), quantized.size());
        d.download(scale_buffer, 0, scales.data(), scales.size() * sizeof(float));
        for (uint32_t h = 0; h < nh; ++h) {
            std::vector<float> g(gu.begin() + size_t(2 * h) * cols, gu.begin() + size_t(2 * h + 1) * cols);
            cpu::Xq x;
            situ::activate(g.data(), gu.data() + size_t(2 * h + 1) * cols, cols, hits.factors[2 * h], hits.factors[2 * h + 1], gc, uc, int(block), x);
            for (uint32_t i = 0; i < cols; ++i)  // the AVX2 path (activate) equals the scalar one
                expect(situ::u32(g[i]) == situ::u32(situ::value(gu[size_t(2 * h) * cols + i] * hits.factors[2 * h], gu[size_t(2 * h + 1) * cols + i] * hits.factors[2 * h + 1], gc, 1.f / gc, uc, 1.f / uc)),
                       "SiTU AVX2 != scalar at " + std::to_string(i));
            for (uint32_t b = 0; b < blocks; ++b)
                if (std::memcmp(&x.d[b], &scales[size_t(h) * blocks + b], 4)) {
                    uint32_t at = b * block;  // the CPU block max
                    for (uint32_t i = b * block; i < std::min(cols, (b + 1) * block); ++i) if (std::fabs(g[i]) > std::fabs(g[at])) at = i;
                    const float gi = gu[size_t(2 * h) * cols + at] * hits.factors[2 * h], ui = gu[size_t(2 * h + 1) * cols + at] * hits.factors[2 * h + 1];
                    std::printf("SiTU mismatch h %u block %u (%u): card scale %a cpu %a; max at %u: g %a u %a cpu v %a\n", h, b, block, scales[size_t(h) * blocks + b], x.d[b], at, gi, ui, g[at]);
                    break;
                }
            expect(std::memcmp(x.d.data(), scales.data() + size_t(h) * blocks, blocks * sizeof(float)) == 0, "SiTU block scales: card != CPU");
            expect(std::memcmp(x.q.data(), quantized.data() + size_t(h) * cols, cols) == 0, "SiTU int8 values: card != CPU");
        }
        expect(scales.back() == -1.f && quantized[size_t(nh) * cols] == -128, "activation tail guard");
    }
    // accuracy against the libm formula (the exact steps above replace std::tanh / std::exp)
    float worst = 0.f;
    for (int i = 0; i < 20000; ++i) {
        const float g = nd(rng) * 3.f, u = nd(rng) * 10.f;
        const double ref = double(gc) * std::tanh(double(g) / gc) / (1.0 + std::exp(-double(g))) * double(uc) * std::tanh(double(u) / uc);
        const float v = situ::value(g, u, gc, 1.f / gc, uc, 1.f / uc);
        worst = std::max(worst, float(std::abs(v - ref) / std::max(1e-3, std::abs(ref))));
    }
    expect(worst < 1e-5f, "SiTU accuracy vs libm: " + std::to_string(worst));
}

void test_nvfp4_rows(vk::Device & d, bool bench, const GgufFile * weights = nullptr, uint32_t format = GGML_NVFP4, bool fma_dot = false, int activation_block = 256, uint32_t row_lanes = 16) {
    for (const uint32_t cols : {1152u, 2304u}) {
        const uint32_t rows = weights ? (cols == 1152 ? 2304u : 1152u) : bench ? 2304u : 111u;
        const size_t rb = size_t(cpu::kq_row_bytes(format, int(cols)));
        std::vector<char> pool;
        if (weights) {
            const auto & w = weights->tensors.at(cols == 1152 ? "blk.0.ffn_down_exps.weight" : "blk.0.ffn_gate_exps.weight");
            if (w.type != GGML_NVFP4 || w.ne[0] != cols || w.ne[1] != rows || w.parts.size() < 3)
                throw std::runtime_error("expected Inkling NVFP4 expert rows");
            for (size_t expert : {0, 57, 121}) {
                const auto bytes = weights->read(w.parts.at(expert));
                pool.insert(pool.end(), bytes.begin(), bytes.end());
            }
        } else {
            const auto fixture = random_rows(format, cols, rows * 3);
            pool.assign(fixture.begin(), fixture.end());
        }
        const uint32_t count = 2, slots[] = {2, 0};
        uint32_t hits[17] = {count, slots[0], slots[1]};
        std::vector<cpu::Xq> activations(count);
        std::vector<int8_t> q;
        std::vector<float> scales;
        for (auto & activation : activations) {
            auto x = randoms(cols, -2.f, 2.f);
            cpu::quantize_x(x.data(), int(cols), activation, activation_block);
            q.insert(q.end(), activation.q.begin(), activation.q.end());
            scales.insert(scales.end(), activation.d.begin(), activation.d.end());
        }
        Buffer wb = upload(d, pool.data(), pool.size()), qb = upload(d, q.data(), q.size());
        Buffer sb = upload(d, scales), hb = upload(d, hits, sizeof(hits));
        Buffer yb = d.device_buffer(count * rows * sizeof(float));
        const bool q8 = format == GGML_Q8_0;
        const std::string pipeline = q8
            ? std::string(fma_dot ? "inkling_q8_rows_fma" : "inkling_q8_rows") + (activation_block == 32 ? "_32" : "")
            : activation_block == 32 ? (row_lanes == 8 ? "nvfp4_rows_fma8_32" : "nvfp4_rows_32")
            : !fma_dot ? "nvfp4_rows"
            : row_lanes == 16 ? "nvfp4_rows_fma" : "nvfp4_rows_fma" + std::to_string(row_lanes);
        for (uint32_t per_hit : {0u, 1u}) {
            const uint32_t rows_per_group = 64 / row_lanes;
            const uint32_t push[] = {cols, rows, uint32_t(rb), per_hit};
            Graph graph(d);
            const int reps = bench ? 20 : 1;
            graph.timestamp(0);
            for (int i = 0; i < reps; ++i)
                graph.dispatch(d.pipeline(pipeline), {wb, qb, yb, hb, sb}, push, sizeof(push), (rows + rows_per_group - 1) / rows_per_group, 1, count + 1);
            graph.barrier();
            graph.timestamp(1);
            graph.run();
            if (bench) graph.run();
            const auto deltas = d.timestamps(2);
            const auto y = download(d, yb, count * rows);
            std::vector<float> ref(rows);
            for (uint32_t h = 0; h < count; ++h) {
                cpu::kq_matvec(format, reinterpret_cast<const uint8_t *>(pool.data()) + slots[h] * rows * rb, int(cols), activations[per_hit ? h : 0],
                               0, int(rows), ref.data());
                expect(std::memcmp(ref.data(), y.data() + h * rows, rows * sizeof(float)) == 0,
                       "Inkling GPU expert type " + std::to_string(format) + " differs from CPU at width " + std::to_string(cols));
            }
            if (bench) {
                const double ns = double(deltas[1] - deltas[0]) * d.timestamp_ns() / reps;
                std::printf("%s %ux%u x%u: %.1f us, %.1f GB/s\n", pipeline.c_str(), rows, cols, count, ns / 1e3, count * rows * rb / ns);
            }
        }
    }
}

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

void test_inkling_attention(vk::Device & d, bool fp16_cache) {
    constexpr uint32_t hd = 128, rel = 16, record = hd * 2 + rel + 1;
    constexpr uint32_t heads = 6, kv_heads = 2, extent = 101, queries = 7, pos = 137;
    const uint32_t step[] = {0, pos};
    auto input = randoms(queries * heads * record, -3.f, 3.f);
    for (uint32_t q = 0; q < queries; ++q) input[(q * heads + 2) * record + record - 1] = 13.f;
    const auto weights = randoms(heads * (hd + rel) + rel * extent, -1.4f, 1.4f);
    auto to_bf16 = [](float x) {
        uint32_t bits = std::bit_cast<uint32_t>(x);
        return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    };
    auto from_bf16 = [](uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); };
    const auto & pipeline = d.pipeline(fp16_cache ? "inkling_attention_fp16" : "inkling_attention");
    auto cache_store = [&](float x) { return fp16_cache ? float_to_half(x) : to_bf16(x); };
    auto cache_load = [&](uint16_t x) { return fp16_cache ? half_to_float(x) : from_bf16(x); };
    Buffer ib = upload(d, input), wb = upload(d, weights), sb = upload(d, step, sizeof(step));
    const size_t output_size = queries * heads * hd;
    for (uint32_t window : {0u, 129u}) {
        const uint32_t ring = window ? window + queries - 1 : 0;
        const uint32_t rows = ring ? ring : pos + queries;
        const auto kf = randoms(size_t(rows) * kv_heads * hd, -1.35f, 1.35f);
        const auto vf = randoms(kf.size(), -2.f, 2.f);
        std::vector<uint16_t> k(kf.size()), v(vf.size());
        std::transform(kf.begin(), kf.end(), k.begin(), cache_store);
        std::transform(vf.begin(), vf.end(), v.begin(), cache_store);
        Buffer kb = upload(d, k.data(), k.size() * sizeof(uint16_t));
        Buffer vb = upload(d, v.data(), v.size() * sizeof(uint16_t));
        Buffer ob = d.device_buffer(output_size * sizeof(float));
        struct {
            uint32_t heads, kv_heads, window, ring, extent, first_query;
            float q_clip, rel_clip, log_floor, log_alpha;
        } push{heads, kv_heads, window, ring, extent, 0, 22.627417f, 8.f, 64.f, window ? 0.f : 0.1f};
        {
            Graph graph(d);
            graph.dispatch(pipeline, {ib, kb, vb, wb, ob, sb}, &push, sizeof(push), heads, queries);
            graph.run();
        }
        const auto batch = download(d, ob, output_size);
        {
            Graph graph(d);
            for (uint32_t q = 0; q < queries; ++q) {
                push.first_query = q;
                graph.dispatch(pipeline, {ib, kb, vb, wb, ob, sb}, &push, sizeof(push), heads);
            }
            graph.run();
        }
        const auto single = download(d, ob, output_size);
        expect(batch == single, "Inkling attention verify block equals individual queries");
        double worst = 0;
        for (uint32_t q = 0; q < queries; ++q) {
            const uint32_t query_pos = pos + q, first = window ? query_pos + 1 - window : 0;
            const float tau = 1.f + push.log_alpha * std::log(std::max(float(query_pos + 1) / push.log_floor, 1.f));
            for (uint32_t h = 0; h < heads; ++h) {
                const uint32_t base = (q * heads + h) * record;
                const auto kv_row = [=](uint32_t t) { return ((ring ? t % ring : t) * kv_heads + h / (heads / kv_heads)) * hd; };
                auto query = [&](uint32_t offset, uint32_t count, float clip) {
                    std::vector<float> out(count);
                    double norm = 0;
                    for (uint32_t i = 0; i < count; ++i) {
                        out[i] = input[base + offset + i] * weights[h * (hd + rel) + offset + i];
                        norm += double(out[i]) * out[i];
                    }
                    const float scale = std::min(1.0, clip / (std::sqrt(norm) + 1e-6));
                    for (float & x : out)
                        x = fp16_cache ? (x * scale) * tau : from_bf16(to_bf16(tau * from_bf16(to_bf16(x * scale))));
                    return out;
                };
                const auto qv = query(0, hd, push.q_clip);
                const auto rv = query(hd, rel, push.rel_clip);
                const double sink = input[base + record - 1];
                double max_score = sink;
                std::vector<double> scores;
                for (uint32_t t = first; t <= query_pos; ++t) {
                    double dot = 0;
                    for (uint32_t i = 0; i < hd; ++i) dot += double(qv[i]) * cache_load(k[kv_row(t) + i]);
                    dot /= std::sqrt(double(hd));
                    const uint32_t dist = query_pos - t;
                    if (dist < extent)
                        for (uint32_t i = 0; i < rel; ++i)
                            dot += double(rv[i]) * weights[heads * (hd + rel) + i * extent + dist];
                    max_score = std::max(max_score, dot);
                    scores.push_back(dot);
                }
                double denom = std::exp(sink - max_score);
                std::vector<double> value(hd, 0);
                for (uint32_t t = first; t <= query_pos; ++t) {
                    const double mass = std::exp(scores[t - first] - max_score);
                    denom += mass;
                    for (uint32_t i = 0; i < hd; ++i) value[i] += mass * cache_load(v[kv_row(t) + i]);
                }
                for (uint32_t i = 0; i < hd; ++i) {
                    const double ref = value[i] / denom * sigmoid(input[base + hd + rel + i]);
                    const auto actual = batch[(q * heads + h) * hd + i];
                    worst = std::max(worst, std::abs(actual - ref));
                    expect(close(actual, ref, 3e-5), "Inkling Vulkan attention vs CPU oracle");
                }
            }
        }
        std::printf("Inkling attention %s window=%u: 7/7 single vs batch, max absolute error %.3g\n", fp16_cache ? "FP16" : "BF16", window, worst);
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

// QSA (shaders/qsa.comp + the attention *_qsa variants) against host references: the selection against the CPU oracle
// qsa_select_visible (qwen4exp.cpp), the scores bit for bit (one fma chain per (query, head)), norms / RoPE within FP32
// rounding of the GPU inverse square root, attention against an FP64 softmax over the oracle's positions.
namespace qsa_ref {
constexpr uint32_t kDim = 128, kHeads = 4, kRatio = 4, kRing = 512, kRot = 64;
constexpr float kTheta = 1e7f, kEps = 1e-6f;
struct Push { uint32_t dim, ring, n, ratio, rot, blocks, width, need_cap; float eps; };
std::vector<float> table(uint32_t rows) {
    std::vector<float> t(size_t(rows) * kRot);
    for (uint32_t p = 0; p < rows; ++p)
        for (uint32_t i = 0; i < kRot / 2; ++i) {
            const double a = double(p) / std::pow(double(kTheta), double(2 * i) / kRot);
            t[(size_t(p) * kRot / 2 + i) * 2] = float(std::cos(a));
            t[(size_t(p) * kRot / 2 + i) * 2 + 1] = float(std::sin(a));
        }
    return t;
}
// the shader's RMS norm (fixed tree of squares) + RoPE at `at`, double after the sum of squares
std::vector<float> norm_rope(const float * x, const std::vector<float> & w, const std::vector<float> & tab, uint32_t at) {
    float tree[kDim];
    for (uint32_t d = 0; d < kDim; ++d) tree[d] = x[d] * x[d];
    for (uint32_t h = kDim / 2; h > 0; h >>= 1)
        for (uint32_t d = 0; d < h; ++d) tree[d] = tree[d] + tree[d + h];
    const double inv = 1.0 / std::sqrt(double(tree[0]) / kDim + double(kEps));
    std::vector<float> y(kDim);
    for (uint32_t d = 0; d < kDim; ++d) {
        double v = x[d] * inv * w[d];
        if (d < kRot) {
            const uint32_t hr = kRot / 2, o = d < hr ? d + hr : d - hr;
            const double ov = x[o] * inv * w[o], c = tab[(size_t(at) * hr + d % hr) * 2], s = tab[(size_t(at) * hr + d % hr) * 2 + 1];
            v = d < hr ? v * c - ov * s : v * c + ov * s;
        }
        y[d] = float(v);
    }
    return y;
}
float score(const float * q, const float * k) {
    float total = 0.f;
    for (uint32_t h = 0; h < kHeads; ++h) {
        float a = 0.f;
        for (uint32_t d = 0; d < kDim; ++d) a = std::fma(k[d], q[h * kDim + d], a);
        total = total + std::max(a, 0.f);
    }
    return total;
}
// positions entry i of sel stands for (qsa_select.glsl)
uint32_t position(uint32_t i, uint32_t qp, uint32_t width, const uint32_t * sel) {
    if (qp + 1 <= width) return i;
    const uint32_t complete = (qp + 1) / kRatio, tail = (qp + 1) % kRatio;
    if (i < tail) return complete * kRatio + i;
    const uint32_t r = i - tail;
    return sel[r / kRatio] * kRatio + r % kRatio;
}
}  // namespace qsa_ref

void test_qsa(vk::Device & d) {
    using namespace qsa_ref;
    const uint32_t rows = 9000;
    const auto tab = table(rows);
    Buffer tb = upload(d, tab), step = d.host_buffer(16);
    auto set_pos = [&](uint32_t pos) { const uint32_t in[4] = {0, pos, 1, 0}; std::memcpy(step.mapped, in, 16); };
    const auto kw = randoms(kDim, 0.5f, 1.5f), qw = randoms(kDim, 0.5f, 1.5f);
    Buffer kwb = upload(d, kw), qwb = upload(d, qw);
    auto max_err = [](const std::vector<float> & a, const std::vector<float> & b) {
        double e = 0; for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::abs(double(a[i]) - b[i])); return e;
    };
    // key store + pool: two appends (positions 0..4, then 5..14 from position 5) complete blocks 0, 1, 2
    {
        const uint32_t blocks = 8;
        const auto raw = randoms(15 * kDim, -2.f, 2.f);
        Buffer ring = d.device_buffer(size_t(kRing) * kDim * 4), blk = d.device_buffer(size_t(blocks) * kDim * 4);
        d.fill_zero(blk);
        for (auto [pos, n] : {std::pair<uint32_t, uint32_t>{0, 5}, {5, 10}}) {
            Buffer rb = upload(d, raw.data() + size_t(pos) * kDim, size_t(n) * kDim * 4);
            set_pos(pos);
            Push push{kDim, kRing, n, kRatio, kRot, blocks, 67, 17, kEps};
            Graph g(d);
            g.dispatch(d.pipeline("qsa_key_store"), {step, rb, ring}, &push, sizeof(push), (n * kDim + 255) / 256);
            g.dispatch(d.pipeline("qsa_pool"), {step, ring, kwb, tb, blk}, &push, sizeof(push), n / kRatio + 1);
            g.run();
        }
        const auto got = download(d, blk, size_t(blocks) * kDim);
        for (uint32_t b = 0; b < blocks; ++b) {
            std::vector<float> ref(kDim, 0.f);
            if (b < 3) {
                float x[kDim];
                for (uint32_t i = 0; i < kDim; ++i) {
                    float sum = raw[size_t(b * kRatio) * kDim + i];
                    for (uint32_t r = 1; r < kRatio; ++r) sum = sum + raw[size_t(b * kRatio + r) * kDim + i];
                    x[i] = sum * (1.f / float(kRatio));
                }
                ref = norm_rope(x, kw, tab, b * kRatio);
            }
            const std::vector<float> g(got.begin() + b * kDim, got.begin() + (b + 1) * kDim);
            expect(max_err(g, ref) <= 4e-6, "qsa_pool block " + std::to_string(b) + " err " + std::to_string(max_err(g, ref)));
        }
    }
    // query norm + RoPE: 3 tokens at 4097 .. 4099
    {
        const uint32_t n = 3, pos = 4097;
        const auto q = randoms(n * kHeads * kDim, -3.f, 3.f);
        Buffer qb = upload(d, q);
        set_pos(pos);
        Push push{kDim, kRing, n, kRatio, kRot, 8, 67, 17, kEps};
        Graph g(d);
        g.dispatch(d.pipeline("qsa_query"), {step, qb, qwb, tb}, &push, sizeof(push), kHeads, n);
        g.run();
        const auto got = download(d, qb, q.size());
        for (uint32_t r = 0; r < n * kHeads; ++r) {
            const auto ref = norm_rope(&q[size_t(r) * kDim], qw, tab, pos + r / kHeads);
            const std::vector<float> gv(got.begin() + r * kDim, got.begin() + (r + 1) * kDim);
            expect(max_err(gv, ref) <= 4e-6, "qsa_query row " + std::to_string(r) + " err " + std::to_string(max_err(gv, ref)));
        }
    }
    // scores (bit for bit) and top-k (against qsa_select_visible) for 7 queries around a small width and the real one
    for (auto [width, pos0, blocks, same] : {std::tuple<uint32_t, uint32_t, uint32_t, bool>{67, 64, 40, false}, {67, 1200, 400, false},
                                             {67, 1200, 400, true}, {2051, 2046, 900, false}, {2051, 3597, 902, false}}) {
        const uint32_t n = 7, need_cap = (width - 1) / kRatio + 1;
        auto keys = randoms(size_t(blocks) * kDim), q = randoms(n * kHeads * kDim);
        // planted ties: whole-number keys / queries for a third of the blocks give exactly equal scores
        for (uint32_t b = 0; b < blocks; b += same ? 1 : 3)  // same: every score equal (the lowest blocks win)
            for (uint32_t i = 0; i < kDim; ++i) keys[size_t(b) * kDim + i] = (i % 5 == 0) ? 1.f : 0.f;
        Buffer kb = upload(d, keys), qb = upload(d, q), sc = d.device_buffer(size_t(n) * blocks * 4), sel = d.device_buffer(size_t(n) * need_cap * 4);
        set_pos(pos0);
        Push push{kDim, kRing, n, kRatio, kRot, blocks, width, need_cap, kEps};
        Graph g(d);
        g.dispatch(d.pipeline("qsa_score"), {step, kb, qb, sc}, &push, sizeof(push), (blocks + 255) / 256, (n + 3) / 4);
        g.dispatch(d.pipeline("qsa_topk"), {step, sc, sel}, &push, sizeof(push), 1, n);
        g.run();
        std::vector<uint32_t> gs(size_t(n) * blocks), gsel(size_t(n) * need_cap);
        d.download(sc, 0, gs.data(), gs.size() * 4);
        d.download(sel, 0, gsel.data(), gsel.size() * 4);
        const std::string tag = " width " + std::to_string(width) + " pos " + std::to_string(pos0) + (same ? " ties" : "");
        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t qp = pos0 + t;
            if (qp + 1 <= width) continue;  // dense: neither kernel writes
            const uint32_t complete = (qp + 1) / kRatio;
            if (complete > blocks) continue;
            // GLSL fma() need not be fused (Vulkan: inherited from mul + add): equal bits where the driver fuses, else
            // within a few ulp; the selection is checked on the GPU's own scores
            std::vector<float> got(complete);
            uint32_t bits = 0, far = 0;
            for (uint32_t b = 0; b < complete; ++b) {
                const float r = score(&q[size_t(t) * kHeads * kDim], &keys[size_t(b) * kDim]);
                got[b] = std::bit_cast<float>(gs[size_t(t) * blocks + b]);
                bits += std::bit_cast<uint32_t>(r == 0.f ? 0.f : r) != gs[size_t(t) * blocks + b];
                far += !(std::abs(double(got[b]) - r) <= 1e-5 * (1.0 + std::abs(double(r))));
            }
            expect(far == 0, "qsa_score" + tag + " token " + std::to_string(t) + ": " + std::to_string(far) + " off");
            if (bits) std::cout << "note: qsa_score" << tag << " token " << t << ": " << bits << " scores not bit-equal to the fused host chain\n";
            const auto oracle = qsa_select_visible(got, int(qp + 1), int(qp), int(kRatio), int(width - kRatio + 1));
            std::vector<uint32_t> got_pos, want_pos;
            for (uint32_t i = 0; i < std::min(qp + 1, width); ++i) got_pos.push_back(position(i, qp, width, &gsel[size_t(t) * need_cap]));
            for (size_t i = 0; i < oracle.positions.size(); ++i) if (oracle.valid[i]) want_pos.push_back(uint32_t(oracle.positions[i]));
            std::sort(got_pos.begin(), got_pos.end());
            std::sort(want_pos.begin(), want_pos.end());
            expect(got_pos == want_pos, "qsa_topk selection == qsa_select_visible" + tag + " token " + std::to_string(t));
        }
    }
    // attention over the selection: decode (split + merge) and prefill, against FP64 over the oracle's positions
    {
        const uint32_t heads = 16, kvh = 2, hd = 256, width = 2051, need_cap = 513, ctx = 2700, kvw = kvh * hd;
        const uint32_t blocks = ctx / kRatio, n = 4, pos0 = 2696;  // tokens 2696 .. 2699 (sparse), plus a dense-regime run below
        auto k = randoms(size_t(ctx) * kvw), v = randoms(size_t(ctx) * kvw);
        std::vector<uint16_t> kh(k.size()), vh(v.size());
        for (size_t i = 0; i < k.size(); ++i) { kh[i] = float_to_half(k[i]); k[i] = half_to_float(kh[i]); vh[i] = float_to_half(v[i]); v[i] = half_to_float(vh[i]); }
        Buffer kc = upload(d, kh.data(), kh.size() * 2), vc = upload(d, vh.data(), vh.size() * 2);
        const auto bsc = randoms(blocks, 0.f, 10.f);
        for (uint32_t base : {pos0, 1500u}) {
            const uint32_t nq = base == pos0 ? n : 2;
            std::vector<uint32_t> sel(size_t(nq) * need_cap, 0);
            std::vector<std::vector<uint32_t>> want(nq);
            for (uint32_t t = 0; t < nq; ++t) {
                const uint32_t qp = base + t, complete = (qp + 1) / kRatio;
                const auto o = qsa_select_visible(std::vector<float>(bsc.begin(), bsc.begin() + complete), int(qp + 1), int(qp), int(kRatio), 2048);
                for (size_t i = 0; i < o.positions.size(); ++i) if (o.valid[i]) want[t].push_back(uint32_t(o.positions[i]));
                if (qp + 1 <= width) continue;
                // sel as qsa_topk writes it: the top-need blocks but the last ascending, then the last (the need-th key)
                std::vector<uint32_t> ord(complete);
                std::iota(ord.begin(), ord.end(), 0u);
                std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return bsc[a] > bsc[b] || (bsc[a] == bsc[b] && a < b); });
                const uint32_t need = std::min(complete, need_cap);
                std::vector<uint32_t> top(ord.begin(), ord.begin() + need - 1);
                std::sort(top.begin(), top.end());
                std::copy(top.begin(), top.end(), sel.begin() + size_t(t) * need_cap);
                sel[size_t(t) * need_cap + need - 1] = ord[need - 1];
            }
            const auto q = randoms(size_t(nq) * heads * 2 * hd);
            Buffer qb = upload(d, q), sb = upload(d, sel.data(), sel.size() * 4), ob = d.device_buffer(size_t(nq) * heads * hd * 4);
            auto reference = [&](uint32_t t, uint32_t h, uint32_t j) {
                const uint32_t off = (h / (heads / kvh)) * hd;
                const float * qh = &q[(size_t(t) * heads + h) * 2 * hd];
                std::vector<double> sc;
                double m = -1e300, sum = 0, y = 0;
                for (uint32_t p : want[t]) {
                    double s = 0;
                    for (uint32_t i = 0; i < hd; ++i) s += double(qh[i]) * k[size_t(p) * kvw + off + i];
                    sc.push_back(s / 16.0); m = std::max(m, sc.back());
                }
                for (size_t i = 0; i < sc.size(); ++i) { const double e = std::exp(sc[i] - m); sum += e; y += e * v[size_t(want[t][i]) * kvw + off + j]; }
                return y / sum * sigmoid(qh[hd + j]);
            };
            set_pos(base);
            struct { uint32_t heads, kv_heads, hd, q_stride; float scale; uint32_t width, ratio, need_cap; } pp{heads, kvh, hd, 2 * hd, 1.f / 16.f, width, kRatio, need_cap};
            {
                Graph g(d);
                g.dispatch(d.pipeline("attention_prefill_qsa"), {qb, kc, vc, ob, step, sb}, &pp, sizeof(pp), heads, nq);
                g.run();
            }
            const auto o = download(d, ob, size_t(nq) * heads * hd);
            uint32_t bad = 0;
            for (uint32_t t = 0; t < nq; ++t)
                for (uint32_t h = 0; h < heads; h += 5)
                    for (uint32_t j = 0; j < hd; j += 7) bad += !close(o[(size_t(t) * heads + h) * hd + j], reference(t, h, j), 2e-5);
            expect(bad == 0, "attention_prefill_qsa pos " + std::to_string(base) + ": " + std::to_string(bad) + " off");
            // decode: the first token alone through the split + merge pair
            const uint32_t chunks = (width + 127) / 128;
            Buffer part = d.device_buffer(size_t(heads) * chunks * (2 + hd) * 4);
            struct { uint32_t heads, kv_heads, hd, q_stride, chunks; float scale; uint32_t width, ratio; } sp{heads, kvh, hd, 2 * hd, chunks, 1.f / 16.f, width, kRatio};
            const uint32_t mp[5] = {heads, hd, 2 * hd, chunks, width};
            {
                Graph g(d);
                g.dispatch(d.pipeline("attention_split_qsa"), {qb, kc, vc, part, step, sb}, &sp, sizeof(sp), heads, chunks);
                g.dispatch(d.pipeline("attention_merge_qsa"), {qb, part, ob, step}, mp, sizeof(mp), heads);
                g.run();
            }
            const auto od = download(d, ob, size_t(heads) * hd);
            bad = 0;
            for (uint32_t h = 0; h < heads; ++h)
                for (uint32_t j = 0; j < hd; j += 3) bad += !close(od[size_t(h) * hd + j], reference(0, h, j), 2e-5);
            expect(bad == 0, "attention_split_qsa pos " + std::to_string(base) + ": " + std::to_string(bad) + " off");
        }
    }
    // the table RoPE (main attention): rope_tab / rope_batch_tab against the table rotation
    {
        const uint32_t heads = 3, stride = 2 * kRot, pos = 8000, n = 2;
        auto x = randoms(size_t(n) * heads * stride);
        Buffer xa = upload(d, x), xb = upload(d, x);
        set_pos(pos);
        struct { uint32_t heads, stride, rot; float log2_theta; } rp{heads, stride, kRot, std::log2(kTheta)};
        struct { uint32_t heads, stride, rot; float log2_theta; uint32_t n, token_stride; } bp{heads, stride, kRot, std::log2(kTheta), n, heads * stride};
        Graph g(d);
        g.dispatch(d.pipeline("rope_tab"), {xa, step, tb}, &rp, sizeof(rp), (heads * kRot / 2 + 63) / 64);
        g.dispatch(d.pipeline("rope_batch_tab"), {xb, step, tb}, &bp, sizeof(bp), (heads * kRot / 2 + 63) / 64, n);
        g.run();
        const auto ra = download(d, xa, x.size()), rb = download(d, xb, x.size());
        for (uint32_t t = 0; t < n; ++t)
            for (uint32_t h = 0; h < heads; ++h)
                for (uint32_t i = 0; i < stride; ++i) {
                    const size_t at = (size_t(t) * heads + h) * stride;
                    double ref = x[at + i];
                    if (i < kRot) {
                        const uint32_t kk = i % (kRot / 2);
                        const double c = tab[(size_t(pos + t) * kRot / 2 + kk) * 2], s = tab[(size_t(pos + t) * kRot / 2 + kk) * 2 + 1];
                        const double a = x[at + kk], b = x[at + kk + kRot / 2];
                        ref = i < kRot / 2 ? a * c - b * s : a * s + b * c;
                    }
                    if (t == 0) expect(close(ra[at + i], ref, 1e-6), "rope_tab");
                    expect(close(rb[at + i], ref, 1e-6), "rope_batch_tab");
                }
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
    // qwen4exp GDN output norm and sigmoid gate (fn_gated_rms)
    Buffer q4ob = upload(d, o);
    struct { uint32_t h, c, n; float eps; } q4op{dv, 0, 0, 1e-6f};
    {
        Graph g(d);
        g.dispatch(d.pipeline("q4_gdn_out"), {q4ob, zb, nwb}, &q4op, sizeof(q4op), vh);
        g.run();
    }
    const auto q4go = download(d, q4ob, vh * dv);
    for (uint32_t h = 0; h < vh; ++h) {
        double ss = 0;
        for (uint32_t i = 0; i < dv; ++i) ss += double(o[h * dv + i]) * o[h * dv + i];
        const double fct = 1.0 / std::sqrt(ss / dv + 1e-6);
        for (uint32_t i = 0; i < dv; ++i) {
            const double zv = z[h * dv + i], ref = o[h * dv + i] * fct * nw[i] * sigmoid(float(zv));
            expect(close(q4go[h * dv + i], ref, 1e-5 * std::abs(ref) + 1e-6), "q4_gdn_out");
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

void test_b8_matmul(vk::Device & d) {
    std::mt19937 rng_iq(11);
    for (uint32_t type : {GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_IQ4_XS}) {
        const std::vector<uint32_t> col_list = (type == GGML_Q8_0) ? std::vector<uint32_t>{128u, 256u, 512u, 2048u} : std::vector<uint32_t>{256u, 512u, 2048u};
        for (uint32_t cols : col_list) {
            const uint32_t rows = 37;
            std::vector<unsigned char> w;
            if (type == GGML_IQ4_XS) {
                const uint32_t bb = vk::iq_block_bytes(type), blocks = rows * cols / 256;
                w.resize(size_t(blocks) * bb + 4);
                for (auto & b : w) b = uint8_t(rng_iq());
                const uint16_t h = 0x211f;
                for (uint32_t k = 0; k < blocks; ++k) std::memcpy(w.data() + size_t(k) * bb, &h, 2);
            } else {
                w = random_rows(type, cols, rows);
            }
            for (uint32_t Q : {8u, 16u}) {
                const std::string pfx = Q == 8u ? "b8_" : "b16_";
                auto x = randoms(Q * cols);
                Buffer xb = upload(d, x), yb = d.device_buffer(Q * rows * 4);
                const auto split = type == GGML_Q8_0 ? vk::q8_split(w.data(), size_t(rows) * cols / 32) : std::vector<unsigned char>(4);
                Buffer wb = type == GGML_Q8_0 ? upload(d, split.data(), split.size()) : upload(d, w.data(), w.size());
                const std::vector<float> y0(Q * rows, 0.25f);
                for (uint32_t acc : {0u, 1u}) {
                    d.upload(yb, 0, y0.data(), y0.size() * 4);
                    Graph g(d);
                    if (type == GGML_Q8_0) {
                        const uint32_t push[4] = {cols, rows, vk::q8_d_word(size_t(rows) * cols / 32), acc};
                        g.dispatch(d.pipeline(pfx + "q8"), {wb, xb, yb, wb}, push, sizeof(push), (rows + 31) / 32);
                    } else if (type == GGML_IQ4_XS) {
                        const uint32_t push[4] = {cols, rows, cols / 256 * vk::iq_block_bytes(type) / 4, acc};
                        g.dispatch(d.pipeline(pfx + "iq4_xs"), {wb, xb, yb}, push, sizeof(push), (rows + 31) / 32);
                    } else {
                        const uint32_t push[4] = {cols, rows, words(type, cols), acc};
                        g.dispatch(d.pipeline(pfx + suffix(type)), {wb, xb, yb, wb}, push, sizeof(push), (rows + 31) / 32);
                    }
                    g.run();
                    const auto y = download(d, yb, Q * rows);
                    std::vector<float> row(cols);
                    const size_t rb = type == GGML_IQ4_XS ? size_t(cols / 256) * vk::iq_block_bytes(type) : w.size() / rows;
                    double worst = 0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        dequantize_host(type, w.data() + r * rb, row.data(), cols);
                        for (uint32_t q = 0; q < Q; ++q) {
                            double ref = acc ? y0[q * rows + r] : 0.0, mag = 0;
                            for (uint32_t c = 0; c < cols; ++c) { ref += double(row[c]) * x[q * cols + c]; mag += std::abs(double(row[c]) * x[q * cols + c]); }
                            worst = std::max(worst, std::abs(y[q * rows + r] - ref) / (mag + 1e-12));
                            expect(close(y[q * rows + r], ref, 1e-5 * mag + 1e-6), pfx + "type=" + std::to_string(type) + " cols=" + std::to_string(cols));
                        }
                    }
                    if (acc == 0) std::cout << pfx << "type=" << type << " cols=" << cols << " max_rel=" << worst << '\n';
                }
            }
        }
    }
}

void test_dflash2_ops(vk::Device & d) {
    // 1. df_conv (B=8, C=256, group=16, G=16, ds=64, side=0 & 1)
    {
        const uint32_t B = 8, C = 256, group = 16, G = C / group, ds = 4 * G;
        auto h = randoms(B * C), dyn = randoms(B * ds), base = randoms(4 * C);
        Buffer hb = upload(d, h), db = upload(d, dyn), bb = upload(d, base), yb = d.device_buffer(B * C * 4);
        for (uint32_t side : {0u, 1u}) {
            Graph g(d);
            const uint32_t push[4] = {C, ds, group, side};
            g.dispatch(d.pipeline("df_conv"), {hb, db, bb, yb}, push, sizeof(push), (C + 255) / 256, B);
            g.run();
            const auto y = download(d, yb, B * C);
            for (uint32_t t = 0; t < B; ++t)
                for (uint32_t c = 0; c < C; ++c) {
                    double ref = 0.0;
                    for (uint32_t tap = 0; tap < 2; ++tap) {
                        if (t < tap) continue;
                        const uint32_t ci = tap + 2 * side;
                        ref += (double(dyn[t * ds + c / group + G * ci]) + double(base[ci * C + c])) * double(h[(t - tap) * C + c]);
                    }
                    expect(close(y[t * C + c], ref, 1e-5), "df_conv side=" + std::to_string(side));
                }
        }
    }
    // 2. df_topk16 (rows=3, len=5000, chunks=64)
    {
        const uint32_t rows = 3, len = 5000, chunks = 64;
        auto x = randoms(rows * len);
        x[0 * len + 123] = 50.0f; x[0 * len + 4567] = 50.0f;  // exact tie test
        Buffer xb = upload(d, x), pv = d.device_buffer(rows * chunks * 16 * 4), pi = d.device_buffer(rows * chunks * 16 * 4);
        Buffer ov = d.device_buffer(rows * 16 * 4), oi = d.device_buffer(rows * 16 * 4);
        Graph g(d);
        const uint32_t p0[3] = {len, chunks, 0u}, p1[3] = {len, chunks, 1u};
        g.dispatch(d.pipeline("df_topk16"), {xb, oi, pv, pi}, p0, sizeof(p0), chunks, rows);
        g.barrier();
        g.dispatch(d.pipeline("df_topk16"), {pv, pi, ov, oi}, p1, sizeof(p1), 1, rows);
        g.run();
        const auto vals = download(d, ov, rows * 16);
        std::vector<uint32_t> idxs(rows * 16);
        d.download(oi, 0, idxs.data(), idxs.size() * 4);
        for (uint32_t r = 0; r < rows; ++r) {
            std::vector<uint32_t> ord(len);
            std::iota(ord.begin(), ord.end(), 0u);
            std::partial_sort(ord.begin(), ord.begin() + 16, ord.end(), [&](uint32_t a, uint32_t b) {
                return x[r * len + a] > x[r * len + b] || (x[r * len + a] == x[r * len + b] && a < b);
            });
            for (uint32_t k = 0; k < 16; ++k) {
                expect(idxs[r * 16 + k] == ord[k], "df_topk16 idx");
                expect(vals[r * 16 + k] == x[r * len + ord[k]], "df_topk16 val");
            }
        }
    }
    std::cout << "dflash2 ops (df_conv, df_topk16): PASS\n";
}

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
        if (argc > 1 && std::string(argv[1]) == "--iq") { test_iq_matvec(*d); return failures ? 1 : 0; }
        if (argc > 1 && std::string(argv[1]) == "--qsa") { test_qsa(*d); std::cout << (failures ? "FAILED" : "PASS") << '\n'; return failures ? 1 : 0; }
        if (argc > 1 && std::string(argv[1]) == "--bench") { bench(*d); bench_matmul(*d); return 0; }
        if (argc > 1 && std::string(argv[1]) == "--bench-matmul") { bench_matmul(*d); return 0; }
        if (argc > 1 && std::string(argv[1]) == "--bench-gemm") { bench_gemm(*d, argc > 2 ? argv[2] : ""); return 0; }
        if (argc > 1 && std::string(argv[1]) == "--bench-experts") { bench_kq_rows(*d); bench_kq_gemm(*d); return 0; }
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--bench-nvfp4") {
            if (argc == 3) {
                auto weights = gguf_open(argv[2]);
                inkling2_gguf_adapt(weights, InklingExpertLayout::gguf_rows);
                test_nvfp4_rows(*d, true, &weights);
                test_nvfp4_rows(*d, true, &weights, GGML_NVFP4, true);
            } else {
                test_nvfp4_rows(*d, true);
                test_nvfp4_rows(*d, true, nullptr, GGML_NVFP4, true);
                test_nvfp4_rows(*d, true, nullptr, GGML_NVFP4, true, 256, 8);
                test_nvfp4_rows(*d, true, nullptr, GGML_Q8_0);
                test_nvfp4_rows(*d, true, nullptr, GGML_Q8_0, true);
            }
            return failures ? 1 : 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--inkling-projections") {
            test_inkling_projections(*d, argv[2]);
            return failures ? 1 : 0;
        }
        test_matvec(*d);
        test_iq_matvec(*d);
        test_b8_matmul(*d);
        test_dflash2_ops(*d);
        test_bf16_matvec(*d);
        test_inkling_batch_projections(*d);
        test_inkling_kv_checkpoints(*d);
        test_glu(*d);
        test_kq_rows(*d);
        test_inkling_activation_blocks(*d);
        test_nvfp4_rows(*d, false);
        test_nvfp4_rows(*d, false, nullptr, GGML_Q8_0);
        test_nvfp4_rows(*d, false, nullptr, GGML_NVFP4, true);
        test_nvfp4_rows(*d, false, nullptr, GGML_NVFP4, true, 32);
        test_nvfp4_rows(*d, false, nullptr, GGML_NVFP4, true, 256, 8);
        test_nvfp4_rows(*d, false, nullptr, GGML_NVFP4, true, 32, 8);
        test_nvfp4_rows(*d, false, nullptr, GGML_Q8_0, false, 32);
        test_nvfp4_rows(*d, false, nullptr, GGML_Q8_0, true);
        test_nvfp4_rows(*d, false, nullptr, GGML_Q8_0, true, 32);
        test_moe_combine(*d);
        test_matmul(*d);
        test_gemm(*d);
        test_kq_gemm(*d);
        test_batch_kernels(*d);
        test_norm(*d);
        test_rope_silu_argmax(*d);
        test_attention(*d);
        test_inkling_attention(*d, false);
        test_inkling_attention(*d, true);
        test_gdn(*d);
        test_qsa(*d);
        expect(vulkan_resolve_ubatch(0) == 512, "ubatch default 512");
        expect(vulkan_resolve_ubatch(-1) == 512, "ubatch negative default 512");
        expect(vulkan_resolve_ubatch(256) == 256, "ubatch 256 honored");
        expect(vulkan_resolve_ubatch(1024) == 512, "ubatch 1024 clamped to 512");
        expect(vulkan_prefill_chunk(512, 0, 1000) == 512, "prefill chunk pos 0");
        expect(vulkan_prefill_chunk(512, 8192, 1000) == 512, "prefill chunk pos 8192");
        expect(vulkan_prefill_chunk(512, 16384, 1000) == 256, "prefill chunk pos 16384 capped at 256");
        expect(vulkan_prefill_chunk(512, 32768, 1000) == 128, "prefill chunk pos 32768 capped at 128");
        expect(vulkan_prefill_chunk(256, 32768, 90) == 90, "prefill chunk short tail");
        expect(vulkan_prefill_chunk(256, 16384, 1000) == 256, "prefill chunk respects smaller -ub");
    } catch (const std::exception & e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAILED " + std::to_string(failures) : std::string("PASS")) << '\n';
    return failures ? 1 : 0;
}
