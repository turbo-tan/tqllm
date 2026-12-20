#include "dequant.hpp"
#include "device_caps.hpp"
#include "fitq.hpp"
#include "fitq_codec.hpp"
#include "fitq_codes.cuh"
#include "fitq_reference.hpp"
#include "gguf.hpp"
#include "weight_format.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace fitq_reference;
using namespace tqllm::fitq;

inline void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(std::string("FITQ CUDA: ") + cudaGetErrorString(result));
}

template<class T>
class Device {
    T * p_ = nullptr;
public:
    explicit Device(size_t n) { check_cuda(cudaMalloc(&p_, std::max<size_t>(1, n) * sizeof(T))); }
    ~Device() { cudaFree(p_); }
    Device(const Device &) = delete;
    Device & operator=(const Device &) = delete;
    T * get() const { return p_; }
    void put(std::span<const T> x) { check_cuda(cudaMemcpy(p_, x.data(), x.size_bytes(), cudaMemcpyHostToDevice)); }
    std::vector<T> read(size_t n) const {
        std::vector<T> out(n);
        check_cuda(cudaMemcpy(out.data(), p_, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

constexpr const char * names[] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8"};
constexpr Mma kTestMmas[] = {mma_t2, mma_t2p5, mma_t3, mma_t3p5, mma_t4, mma_t5, mma_t6, mma_p8};

template<int C>
__device__ uint32_t ring4(const uint32_t * input, int i, int count) {
    return count == 256 ? decode4<C, 256>(input, i) : decode4<C>(input, i, count);
}

__global__ void test_ring(const uint32_t * input, uint32_t * out, int code, int count) {
    const int i = threadIdx.x;
    if (i >= count / 4) return;
    switch (code) {
        case 0: out[i] = ring4<0>(input, i, count); break;
        case 1: out[i] = ring4<1>(input, i, count); break;
        case 2: out[i] = ring4<2>(input, i, count); break;
        case 3: out[i] = ring4<3>(input, i, count); break;
        case 4: out[i] = ring4<4>(input, i, count); break;
        case 5: out[i] = ring4<5>(input, i, count); break;
        case 6: out[i] = ring4<6>(input, i, count); break;
    }
}

uint32_t xorshift(uint32_t & x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

void check_rings() {
    // FORMAT.md 6.8, CC BY 4.0 (NOTICE). Two short rings have explicit words.
    constexpr uint32_t t25[] = {0xf41bff65, 0xf514495e, 0xfbc95f61, 0xd487f913, 0x5f1414e1,
        0x6c831e85, 0xe5249cac, 0xa095d974, 0x6cd1c189, 0xc8f9b4d9, 0x323f96e8, 0xdcbc25b9, 0x596e0000};
    constexpr uint32_t t3[] = {0xecdb3505, 0xc501d738, 0x0333b1ab, 0xd5db8e28, 0x27c558c7,
        0x17622b89, 0x10777280, 0x3ac6bff3, 0x4a2d848f, 0xad3f23f1, 0x6165cd71, 0xc1bba394,
        0x0ce65770, 0x070ebaf4, 0xda5a095c};
    struct Vector { int code, n; uint32_t sum, checksum; };
    constexpr Vector vectors[] = {
        {0, 256, 32953, 0x43d88e}, {1, 256, 31815, 0x3f11f1}, {2, 256, 33981, 0x40ff36},
        {3, 256, 5395, 0xa6906}, {4, 256, 7444, 0xe8e63}, {5, 256, 29464, 0x395cea},
        {6, 256, 29236, 0x38d490}, {1, 160, 20388, 0x199276}, {1, 32, 3584, 0xde96},
        {2, 160, 20040, 0x18bccd}, {2, 32, 4353, 0x11cc9}, {3, 160, 3394, 0x42672},
        {3, 32, 633, 0x2c29}, {4, 160, 4656, 0x5b47d}, {4, 32, 879, 0x39f6},
        {5, 160, 18894, 0x173b1b}, {5, 32, 3459, 0xdcd3}, {6, 160, 18658, 0x16f249},
        {6, 32, 3540, 0xe2cd},
    };
    Device<uint32_t> input(48), out(64);
    for (const auto & v : vectors) {
        const auto & code = *find_code(names[v.code]);
        std::vector<uint32_t> stream(ring_bytes(code, v.n) / 4);
        uint32_t seed = 0x12345678;
        for (auto & word : stream) word = xorshift(seed);
        if (v.n == 160 && v.code == 1) std::copy(std::begin(t25), std::end(t25), stream.begin());
        if (v.n == 160 && v.code == 2) std::copy(std::begin(t3), std::end(t3), stream.begin());
        const int bits = v.n / 4 * (code.step_bits - 4 * code.fine_bits);
        if (bits % 32) stream[bits / 32] &= ~0u << (32 - bits % 32);
        input.put(stream);
        test_ring<<<1, 64>>>(input.get(), out.get(), v.code, v.n);
        check_cuda(cudaGetLastError());
        const auto words = out.read(v.n / 4);
        std::vector<uint8_t> expected(v.n);
        decode_ring(code.name, {reinterpret_cast<const uint8_t *>(stream.data()), stream.size() * 4}, expected);
        uint32_t sum = 0, hash = 0;
        for (int i = 0; i < v.n; ++i) {
            const auto got = uint8_t(words[i / 4] >> (8 * (i % 4)));
            check(got == expected[i], std::string(code.name) + ": device decoder differs");
            sum += got;
            hash += uint32_t(i + 1) * got;
        }
        check(sum == v.sum && hash == v.checksum, std::string(code.name) + "/" + std::to_string(v.n) + ": FORMAT.md 6.8 checksum");
    }
    std::printf("decoder: %zu/19 official rings bit-exact\n", std::size(vectors));
}

std::vector<float> fixed_inputs(int cols, int tokens) {
    std::vector<float> x(size_t(cols) * tokens);
    uint32_t seed = 0x12345678;
    for (auto & v : x) v = float(int(xorshift(seed) % 62501) - 31250) / 32768.f;
    return x;
}

struct Dense {
    const WeightFormat & format;
    Device<char> storage;
    Mat mat;
    static const WeightFormat & lookup(uint32_t type) {
        const auto * f = weight_format(type);
        check(f && f->has_a8() && f->basis() == Basis::Plain && !f->expert_format() &&
              f->max_exact_cols() == 32 && f->max_batch_cols() == 32, "FITQ format registry");
        return *f;
    }
    Dense(uint32_t type, const std::vector<char> & raw, int rows, int cols)
        : format(lookup(type)), storage(raw.size() + 15),
          mat(format.load(raw, rows, cols, [&](const void * from, size_t bytes) {
              check(bytes <= raw.size() + 15, "FITQ size changed unexpectedly");
              storage.put({static_cast<const char *>(from), bytes});
              return storage.get();
          }, nullptr)) {}
};

Activation check_activation(const Dense & dense, const Payload & p, std::span<const float> x) {
    const auto & m = dense.mat;
    const auto expected = activate_cpu(x, 1 << p.hdr.rot_in_log2, p.signs);
    const size_t act_bytes = dense.format.a8_act_bytes(m.cols, 1);
    check(act_bytes >= expected.q.size() + sizeof(float) + expected.sums.size() * sizeof(int), "FITQ a8_act_bytes");
    Device<float> in(x.size());
    Device<char> act_buf(act_bytes);
    const A8Act act = dense.format.a8_act_view(act_buf.get(), m.cols, 1);
    in.put(x);
    dense.format.act_a8(m, in.get(), 1, m.cols, act, nullptr);
    std::vector<int8_t> got_q(expected.q.size());
    std::vector<int> got_sums(expected.sums.size());
    float got_peak = 0;
    check_cuda(cudaMemcpy(&got_peak, act.amax, sizeof(float), cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(got_q.data(), act.q, got_q.size(), cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(got_sums.data(), act.sum, got_sums.size() * sizeof(int), cudaMemcpyDeviceToHost));
    check(got_peak == expected.peak && got_q == expected.q && got_sums == expected.sums,
          "FITQ activation differs from fp32 CPU mirror");
    return expected;
}

void check_project_modes(const Dense & d, const Device<float> & in, std::span<const float> y_ref, int n, const std::string & name) {
    const auto & m = d.mat;
    const size_t elems = size_t(n) * m.rows;
    const size_t act_bytes = d.format.a8_act_bytes(m.cols, n);
    Device<char> act_buf(act_bytes);
    const A8Act shared = d.format.a8_act_view(act_buf.get(), m.cols, n);
    d.format.act_a8(m, in.get(), n, m.cols, shared, nullptr);

    const size_t ws_bytes = d.format.a8_workspace_bytes(m, n, true);
    Device<char> ws(ws_bytes);
    Device<float> out_f32(elems);
    Device<__nv_bfloat16> out_bf16(elems);
    Device<__half> out_f16(elems);

    d.format.project_a8(m, in.get(), out_f32.get(), A8OutMode::F32, n, nullptr, ws_bytes ? ws.get() : nullptr, &shared);
    const auto got_f32 = out_f32.read(elems);
    check(std::equal(got_f32.begin(), got_f32.end(), y_ref.begin(),
                     [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }),
          name + ": project_a8 F32 with shared_act differs");

    d.format.project_a8(m, in.get(), out_f32.get(), A8OutMode::BF16AsF32, n, nullptr, ws_bytes ? ws.get() : nullptr, &shared);
    const auto got_bf32 = out_f32.read(elems);
    d.format.project_a8(m, in.get(), out_bf16.get(), A8OutMode::BF16, n, nullptr, ws_bytes ? ws.get() : nullptr, &shared);
    const auto got_bf16 = out_bf16.read(elems);
    d.format.project_a8(m, in.get(), out_f16.get(), A8OutMode::F16FromBf16, n, nullptr, ws_bytes ? ws.get() : nullptr, &shared);
    const auto got_f16 = out_f16.read(elems);
    for (size_t i = 0; i < elems; ++i) {
        const uint16_t b = bf16_bits(y_ref[i]);
        const float bf = bf16(b);
        check(std::bit_cast<uint16_t>(got_bf16[i]) == b, name + ": project_a8 BF16 differs");
        check(std::bit_cast<uint32_t>(got_bf32[i]) == std::bit_cast<uint32_t>(bf), name + ": project_a8 BF16AsF32 differs");
        check(std::bit_cast<uint16_t>(got_f16[i]) == std::bit_cast<uint16_t>(__float2half_rn(bf)),
              name + ": project_a8 F16FromBf16 differs");
    }
}

void check_integer_dots(const Dense & d, const Payload & p, std::span<const uint8_t> q,
                        const Activation & a, std::span<const float> x0, const std::string & name,
                        std::span<const int> external_acc = {}) {
    const auto & m = d.mat;
    const int total = std::accumulate(a.sums.begin(), a.sums.end(), 0);
    const int bias = 128 * total;
    std::vector<int> acc_ref(m.rows);
    for (int r = 0; r < m.rows; ++r) {
        int acc = 0;
        for (int c = 0; c < m.cols; ++c) acc += int(a.q[c]) * int(q[size_t(r) * m.cols + c]);
        acc_ref[r] = acc;
    }
    if (!external_acc.empty()) {
        check(external_acc.size() == acc_ref.size(), name + ": external acc.i32 shape");
        check(std::equal(acc_ref.begin(), acc_ref.end(), external_acc.begin()),
              name + ": CPU reference integer dot differs from external acc.i32");
    }

    Device<float> in(m.cols);
    in.put(x0);
    Device<char> act_buf(d.format.a8_act_bytes(m.cols, 1));
    const A8Act act = d.format.a8_act_view(act_buf.get(), m.cols, 1);
    d.format.act_a8(m, in.get(), 1, m.cols, act, nullptr);

    const int splits = split_k(m.cols, m.rows, 1);
    Device<int> accum(size_t(splits) * m.rows);
    check_cuda(cudaMemset(accum.get(), 0, size_t(splits) * m.rows * sizeof(int)));
    kTestMmas[p.hdr.code](m, act, 1, 8, splits, accum.get(), nullptr);
    const auto got = accum.read(size_t(splits) * m.rows);
    for (int r = 0; r < m.rows; ++r) {
        int sum = 0;
        for (int z = 0; z < splits; ++z) sum += got[size_t(z) * m.rows + r];
        check(sum + bias == acc_ref[r], name + ": MMA integer dot differs at row " + std::to_string(r));
    }

    if (p.hdr.code == 7 && (m.cols & 15) == 0 && (reinterpret_cast<uintptr_t>(m.p) & 15u) == 0) {
        check_cuda(cudaMemset(accum.get(), 0, size_t(m.rows) * sizeof(int)));
        p8_gemv(m, act, 1, accum.get(), nullptr, A8OutMode::F32, false, nullptr);
        const auto got_p8 = accum.read(m.rows);
        for (int r = 0; r < m.rows; ++r) {
            check(got_p8[r] + bias == acc_ref[r], name + ": p8_gemv integer dot differs at row " + std::to_string(r));
        }
    }

    if ((m.rows & 3) == 0 && (m.cols & 3) == 0 && size_t(m.rows) * size_t(m.cols) <= (64ULL << 20)) {
        Device<int8_t> w8(size_t(m.rows) * m.cols);
        Device<char> lt_ws(kLtWsBytes);
        dequant_s8(m, w8.get(), nullptr);
        check_cuda(cudaMemset(accum.get(), 0, size_t(m.rows) * sizeof(int)));
        if (gemm_i8_cublas(w8.get(), act.q, m.rows, m.cols, act_stride(m.cols), 1,
                           accum.get(), lt_ws.get(), kLtWsBytes, nullptr)) {
            const auto got_lt = accum.read(m.rows);
            for (int r = 0; r < m.rows; ++r) {
                check(got_lt[r] + bias == acc_ref[r], name + ": cuBLASLt int8 dot differs at row " + std::to_string(r));
            }
        }
    }
}

void check_dense(const Dense & d, const Payload & p, std::span<const uint8_t> q, const std::string & name,
                 std::span<const float> x, int widths, std::span<const float> golden = {},
                 std::span<const int> golden_acc = {}) {
    const auto & m = d.mat;
    const auto a = check_activation(d, p, x.first(m.cols));
    check_integer_dots(d, p, q, a, x.first(m.cols), name, golden_acc);
    std::vector<uint8_t> neg(p.outputs.empty() ? 0 : m.rows);
    if (!neg.empty()) unpack_signs(p.outputs, neg);
    Device<float> in(x.size()), out(size_t(widths) * m.rows);
    Device<__nv_bfloat16> narrow(m.rows);
    in.put(x);
    d.format.project_a8(m, in.get(), out.get(), A8OutMode::F32, 1, nullptr);
    const auto y = out.read(m.rows);
    const auto expected = reference(p, q, a, m.rows, m.cols, neg);
    double rel = 0, gemm_rel = 0;
    require_relative(y, expected, 7e-7, name + " matvec", &rel);
    if (!golden.empty()) {
        double oracle_error;
        require_relative(y, golden, 7e-7, name + " oracle", &oracle_error);
        std::printf("%s: external section 9.3 oracle %.3g max/peak (limit 7e-7)\n", name.c_str(), oracle_error);
    }
    d.format.project_a8(m, in.get(), narrow.get(), A8OutMode::BF16, 1, nullptr);
    const auto b = narrow.read(m.rows);
    for (int r = 0; r < m.rows; ++r)
        if (std::bit_cast<uint16_t>(b[r]) != bf16_bits(y[r])) throw std::runtime_error(name + ": BF16 store");
    check_project_modes(d, in, y, 1, name);
    if (widths > 1) {
        std::vector<float> one;
        for (int n = 0; n < widths; ++n) {
            d.format.project_a8(m, in.get() + size_t(n) * m.cols, out.get() + size_t(n) * m.rows, A8OutMode::F32, 1, nullptr);
        }
        one = out.read(size_t(widths) * m.rows);
        for (int n = 1; n <= widths; ++n) {
            d.format.project_a8(m, in.get(), out.get(), A8OutMode::F32, n, nullptr);
            const auto wide = out.read(size_t(n) * m.rows);
            check(std::equal(wide.begin(), wide.end(), one.begin()), name + ": width-dependent result");
        }
        check_project_modes(d, in, std::span(one).first(size_t(widths) * m.rows), widths, name);
        if (widths >= 32) {
            const int big = 65;
            std::vector<float> x65(size_t(big) * m.cols);
            for (int i = 0; i < big; ++i)
                std::copy_n(x.data() + size_t(i % widths) * m.cols, m.cols, x65.data() + size_t(i) * m.cols);
            Device<float> in65(x65.size()), out65(size_t(big) * m.rows);
            in65.put(x65);
            d.format.project_a8(m, in65.get(), out65.get(), A8OutMode::F32, big, nullptr);
            const auto wide65 = out65.read(size_t(big) * m.rows);
            for (int i = 0; i < big; ++i) {
                const auto got = std::span(wide65).subspan(size_t(i) * m.rows, m.rows);
                const auto exp = std::span(one).subspan(size_t(i % widths) * m.rows, m.rows);
                check(std::equal(got.begin(), got.end(), exp.begin()), name + ": width-65 int8 GEMM differs");
            }
        }
        const auto last = x.subspan(size_t(widths - 1) * m.cols, m.cols);
        auto ref = reference(p, q, activate_cpu(last, 1 << p.hdr.rot_in_log2, p.signs), m.rows, m.cols, neg);
        require_relative(std::span(one).last(m.rows), ref, 7e-7, name + " GEMM", &gemm_rel);
    }
    std::printf("%s: A8 bit-exact, GEMV %.3g, GEMM %.3g max/peak (limit 7e-7), widths 1..%d exact\n",
                name.c_str(), rel, gemm_rel, widths);
}

void check_dequant(const Mat & m, std::span<const float> original, const std::string & name) {
    Device<__half> out(size_t(m.rows) * m.cols);
    m.fmt->dequant_h(m, out.get(), nullptr);
    const auto got = out.read(original.size());
    size_t rounded_differently = 0;
    for (size_t r = 0; r < original.size(); r += m.cols) {
        float peak = 0;
        for (auto v : original.subspan(r, m.cols)) peak = std::max(peak, std::abs(v));
        for (int c = 0; c < m.cols; ++c) {
            const size_t i = r + c;
            const float ref = original[i], expected = __half2float(__float2half_rn(ref));
            const float value = __half2float(got[i]);
            if (value == expected) continue;
            ++rounded_differently;
            if (!(std::abs(value - ref) <= std::abs(expected - ref) + 0x1p-22f * peak))
                throw std::runtime_error(name + ": FP16 original-basis weight differs at " + std::to_string(i));
        }
    }
    std::printf("%s: %zu FP16 original-basis weights checked (%zu rounding ties/near ties, section 7.4)\n",
                name.c_str(), original.size(), rounded_differently);
}

std::vector<char> synthetic(uint8_t code, int rows, int cols, int rot_in, int rot_out) {
    FitqMat hdr;
    hdr.code = code;
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.rot_in_log2 = std::countr_zero(unsigned(rot_in));
    hdr.rot_out_log2 = std::countr_zero(unsigned(rot_out));
    hdr.flags = 2 * (rot_in > 1) + (rot_out > 1);
    hdr.sign_bytes = rot_in > 1 ? (cols + 31) / 32 * 4 : 0;
    hdr.row_scale_bytes = 2 * rows;
    hdr.out_sign_bytes = rot_out > 1 ? (rows + 31) / 32 * 4 : 0;
    hdr.stream_bytes = code == 7 ? rows * cols : rows * cols / 256 * ring_bytes(*find_code(names[code]), 256);
    hdr.centre = code == 7 ? 128.f : find_code(names[code])->centre;
    hdr.unit = code == 7 ? 1.f : 0.125f;
    const size_t total = sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes + hdr.out_sign_bytes + hdr.stream_bytes;
    std::vector<char> raw(total);
    std::memcpy(raw.data(), &hdr, sizeof hdr);
    uint32_t seed = 0x87654321;
    for (size_t i = sizeof hdr; i < total; ++i) raw[i] = char(xorshift(seed) & 255);
    auto mask_signs = [&](size_t off, size_t bytes, int count) {
        if (!bytes) return;
        const int rem = count & 31;
        if (!rem) return;
        uint32_t last = 0;
        std::memcpy(&last, raw.data() + off + bytes - 4, 4);
        last &= (uint32_t(1) << rem) - 1u;
        std::memcpy(raw.data() + off + bytes - 4, &last, 4);
    };
    mask_signs(sizeof hdr, hdr.sign_bytes, cols);
    mask_signs(sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes, hdr.out_sign_bytes, rows);
    for (int r = 0; r < rows; ++r) {
        const uint16_t scale = uint16_t(0x3400 + r);
        std::memcpy(raw.data() + sizeof hdr + hdr.sign_bytes + 2 * r, &scale, sizeof scale);
    }
    return raw;
}

void check_small_input_rotations() {
    constexpr int rows = 32, cols = 64;
    for (int block : {2, 4, 8}) {
        const auto raw = synthetic(7, rows, cols, block, 1);
        const Payload p({raw.data(), raw.size()});
        const Dense d(GGML_FITQ_PLAIN8, raw, rows, cols);
        std::vector<uint8_t> signs(cols);
        unpack_signs(p.signs, signs);
        std::vector<float> original(rows * cols);
        for (int r = 0; r < rows; ++r) {
            std::vector<double> row(cols);
            for (int c = 0; c < cols; ++c) row[c] = (p.streams[r * cols + c] - 128) * f16(p.scales, r);
            rotate(row, block, signs, Rotation::inverse);
            std::copy(row.begin(), row.end(), original.begin() + r * cols);
        }
        check_dequant(d.mat, original, "plain8 rot_in=" + std::to_string(block));

        // A small launch can return correct values despite undersizing its
        // dynamic shared memory. Inspect the requested size as well.
        Device<__half> out(rows * cols);
        cudaGraph_t graph;
        check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        d.format.dequant_h(d.mat, out.get(), cudaStreamPerThread);
        check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        size_t count = 0;
        check_cuda(cudaGraphGetNodes(graph, nullptr, &count));
        check(count == 1, "expected one input dequant kernel when rot_out=1");
        cudaGraphNode_t node;
        check_cuda(cudaGraphGetNodes(graph, &node, &count));
        cudaKernelNodeParams params{};
        check_cuda(cudaGraphKernelNodeGetParams(node, &params));
        check_cuda(cudaGraphDestroy(graph));
        check(params.sharedMemBytes >= 16 * sizeof(float), "input dequant launch must reserve at least 16 floats");
    }
}

void synthetic_check() {
    for (uint8_t code = 0; code < 8; ++code) {
        constexpr int rows = 128, cols = 1024;
        const auto raw = synthetic(code, rows, cols, 512, 128);
        const Payload p({raw.data(), raw.size()});
        Record r;
        r.kind = code == 7 ? "plain8" : "packed";
        r.code = names[code];
        r.shape = {rows, cols};
        const Dense d(GGML_FITQ_T2 + code, raw, rows, cols);
        auto q = stored_rows(r, p.streams, 0, rows);
        check_dense(d, p, q, names[code], fixed_inputs(cols, 32), 32);
    }
    for (int rot_in : {64, 128}) {
        for (int rot_out : {64, 128, 256}) {
            constexpr int rows = 256, cols = 512;
            const uint8_t code = rot_out == 256 ? 7 : 4;  // cover packed and plain8, reg and shared epilogues
            const auto raw = synthetic(code, rows, cols, rot_in, rot_out);
            const Payload p({raw.data(), raw.size()});
            Record r;
            r.kind = code == 7 ? "plain8" : "packed";
            r.code = names[code];
            r.shape = {rows, cols};
            const Dense d(GGML_FITQ_T2 + code, raw, rows, cols);
            auto q = stored_rows(r, p.streams, 0, rows);
            check_dense(d, p, q, std::string(names[code]) + " rot_in=" + std::to_string(rot_in) + " rot_out=" + std::to_string(rot_out),
                        fixed_inputs(cols, 9), 9);
        }
    }
    {
        // Intermediate activate_row path: cols in (5120, 8192] with block_in <= 128.
        constexpr int rows = 128, cols = 6144;
        const auto raw = synthetic(4, rows, cols, 128, 128);
        const Payload p({raw.data(), raw.size()});
        Record r;
        r.kind = "packed";
        r.code = "t4";
        r.shape = {rows, cols};
        const Dense d(GGML_FITQ_T4, raw, rows, cols);
        auto q = stored_rows(r, p.streams, 0, rows);
        check_dense(d, p, q, "t4 cols=6144 rot_in=128", fixed_inputs(cols, 5), 5);
    }
    for (int rot : {2048, 4096, 8192}) {
        constexpr int rows = 128;
        constexpr uint8_t code = 4;  // t4 with MTP-width input rotation
        const auto raw = synthetic(code, rows, rot, rot, 128);
        const Payload p({raw.data(), raw.size()});
        Record r;
        r.kind = "packed";
        r.code = names[code];
        r.shape = {rows, size_t(rot)};
        const Dense d(GGML_FITQ_T4, raw, rows, rot);
        check(!d.format.a8_input_key(raw.data(), raw.size()).empty(),
              "dense a8_input_key must accept rot_in=" + std::to_string(rot));
        auto q = stored_rows(r, p.streams, 0, rows);
        check_dense(d, p, q, "t4 rot_in=" + std::to_string(rot), fixed_inputs(rot, 5), 5);
        std::vector<float> original(size_t(rows) * rot);
        decode_mat_original(code, raw, rows, rot, original.data());
        check_dequant(d.mat, original, "t4 rot_in=" + std::to_string(rot));
    }
    {
        auto bad = synthetic(4, 128, 8192, 16384, 128);
        check(weight_format(GGML_FITQ_T4)->a8_input_key(bad.data(), bad.size()).empty(),
              "dense a8_input_key must refuse rot_in_log2 > 13");
        bool refused = false;
        try { (void) Dense(GGML_FITQ_T4, bad, 128, 8192); }
        catch (const std::runtime_error & e) { refused = std::string(e.what()).find("rot_in_log2") != std::string::npos; }
        check(refused, "dense load must refuse rot_in_log2 > 13");
    }
    {
        // Plain8 draft-vocab sub-head via WeightFormat::slice_host_rows: must match full head bit-for-bit.
        constexpr int rows = 64, cols = 2048;
        const auto full_raw = synthetic(7, rows, cols, cols, 1);
        const std::vector<uint32_t> ids{63, 0, 17, 5, 42, 31, 1, 58, 9, 24, 13, 39, 62};
        const Dense full_d(GGML_FITQ_PLAIN8, full_raw, rows, cols);
        const auto sub_raw = full_d.format.slice_host_rows(full_raw.data(), full_raw.size(), ids.data(), ids.size());
        const Dense sub_d(GGML_FITQ_PLAIN8, sub_raw, int(ids.size()), cols);
        const auto x = fixed_inputs(cols, 1);
        Device<float> in(x.size()), y_full(rows), y_sub(ids.size());
        in.put(x);
        full_d.format.project_a8(full_d.mat, in.get(), y_full.get(), A8OutMode::F32, 1, nullptr);
        sub_d.format.project_a8(sub_d.mat, in.get(), y_sub.get(), A8OutMode::F32, 1, nullptr);
        const auto got_full = y_full.read(rows), got_sub = y_sub.read(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            check(got_sub[i] == got_full[ids[i]], "sliced plain8 draft head logit differs from full head");
        }
        bool threw = false;
        try { (void) weight_format(GGML_FITQ_T4)->slice_host_rows(full_raw.data(), full_raw.size(), ids.data(), ids.size()); }
        catch (const std::runtime_error &) { threw = true; }
        check(threw, "non-plain8 slice_host_rows must throw");
    }
    const auto raw = synthetic(7, 16, 16, 1, 1);
    const Dense d(GGML_FITQ_PLAIN8, raw, 16, 16);
    check(d.format.a8_input_key(raw.data(), raw.size()).empty(), "identity rotation must not expose a shared A8 key");
    auto x = fixed_inputs(16, 1);
    const Payload p({raw.data(), raw.size()});
    check_activation(d, p, x);
    std::vector<float> unrotated(p.streams.size());
    std::vector<__half> half_x(x.size());
    for (size_t i = 0; i < unrotated.size(); ++i) unrotated[i] = (p.streams[i] - 128.f) * f16(p.scales, i / 16);
    check_dequant(d.mat, unrotated, "plain8 identity");
    for (size_t i = 0; i < x.size(); ++i) half_x[i] = __float2half_rn(x[i]);
    Device<float> in(x.size()), y(16);
    Device<__half> half_in(half_x.size());
    in.put(x);
    half_in.put(half_x);
    auto expected = [&](bool half) {
        std::vector<float> ref(16);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c) {
                const float w = unrotated[r * 16 + c];
                const float product = half ? __half2float(__float2half_rn(w)) * __half2float(half_x[c])
                                           : w * bf16(bf16_bits(x[c]));
                ref[r] += product;
            }
        return ref;
    };
    d.format.project_a8(d.mat, in.get(), y.get(), A8OutMode::F32, 1, nullptr);
    require_relative(y.read(16), expected(false), 7e-7, "identity rotation uses A16");
    d.format.matvec_f32(d.mat, half_in.get(), y.get(), 1, nullptr);
    require_relative(y.read(16), expected(true), 7e-7, "FP16 WeightFormat matvec");
    std::fill(x.begin(), x.end(), 0);
    check_activation(d, p, x);
}

void check_plain8_slice(int block, int start, int count) {
    constexpr int rows = 256, cols = 144, tokens = 9;
    const auto raw = synthetic(7, rows, cols, 16, block);
    const Dense d(GGML_FITQ_PLAIN8, raw, rows, cols);
    Mat slice = d.mat;
    slice.rows = count;
    slice.p = static_cast<const char *>(d.mat.p) + start * d.format.row_bytes(cols);
    slice.aux = static_cast<const char *>(d.mat.aux) + start * d.format.aux_row_bytes(cols);
    Device<float> in(cols * tokens), full(rows * tokens), out(count * tokens);
    in.put(fixed_inputs(cols, tokens));
    d.format.project_a8(d.mat, in.get(), full.get(), A8OutMode::F32, 1, nullptr);
    d.format.project_a8(slice, in.get(), out.get(), A8OutMode::F32, 1, nullptr);
    const auto all = full.read(rows);
    const auto part = out.read(count);
    const auto same_float = [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); };
    check(std::equal(part.begin(), part.end(), all.begin() + start, same_float), "plain8 sliced A8 output");
    Device<__nv_bfloat16> narrow(count);
    d.format.project_a8(slice, in.get(), narrow.get(), A8OutMode::BF16, 1, nullptr);
    const auto narrow_part = narrow.read(count);
    for (int r = 0; r < count; ++r)
        check(std::bit_cast<uint16_t>(narrow_part[r]) == bf16_bits(all[start + r]), "plain8 sliced BF16 output");
    d.format.project_a8(d.mat, in.get(), full.get(), A8OutMode::F32, tokens, nullptr);
    d.format.project_a8(slice, in.get(), out.get(), A8OutMode::F32, tokens, nullptr);
    const auto all_wide = full.read(rows * tokens);
    const auto part_wide = out.read(count * tokens);
    for (int t = 0; t < tokens; ++t)
        check(std::equal(part_wide.begin() + t * count, part_wide.begin() + (t + 1) * count,
                         all_wide.begin() + t * rows + start, same_float), "plain8 sliced GEMM output");
    Device<__half> weights(size_t(rows) * cols), sliced(size_t(count) * cols);
    d.format.dequant_h(d.mat, weights.get(), nullptr);
    d.format.dequant_h(slice, sliced.get(), nullptr);
    const auto all_h = weights.read(size_t(rows) * cols);
    const auto part_h = sliced.read(size_t(count) * cols);
    check(std::equal(part_h.begin(), part_h.end(), all_h.begin() + size_t(start) * cols,
                     [](auto a, auto b) { return std::bit_cast<uint16_t>(a) == std::bit_cast<uint16_t>(b); }),
          "plain8 sliced original weights");
    std::printf("plain8 rot_out=%d [%d,%d): A8 GEMV/GEMM and FP16 dequant bit-exact\n", block, start, start + count);
}

void real_check(const char * dir, const fs::path & oracle) {
    const File file(dir);
    const auto & prefix = file.names().at("layers");
    struct Projection { int layer; const char * stored; const char * mapped; };
    constexpr Projection projections[] = {
        {0, "linear_attn.out_proj", "ssm_out"}, {0, "linear_attn.in_proj_qkv", "attn_qkv"},
        {0, "linear_attn.in_proj_z", "attn_gate"}, {3, "self_attn.q_proj", "attn_q"}, {3, "self_attn.o_proj", "attn_output"},
    };
    for (const auto & v : projections) {
        const auto layer = std::to_string(v.layer);
        const auto & r = file.record(prefix + layer + "." + v.stored + ".weight");
        const auto name = "blk." + layer + "." + v.mapped + ".weight";
        const auto raw = pack_matrix_payload(file, r);
        const Payload p(raw);
        const int rows = int(r.shape[0]), cols = int(r.shape[1]);
        const auto q = stored_rows(r, r.part(r.kind == "plain8" ? "u8" : "streams"), 0, rows);
        const Dense d(GGML_FITQ_T2 + p.hdr.code, raw, rows, cols);
        constexpr int n = 9;
        auto x = fixed_inputs(cols, n);
        std::vector<float> expected;
        std::vector<int> expected_acc;
        if (!oracle.empty() && std::string_view(v.mapped) == "ssm_out") {
            const auto base = oracle / "golden" / "a8__dense_l0_out_proj";
            const auto bits = read<uint16_t>(base.string() + ".x.bf16.bin");
            check(bits.size() == size_t(cols), "oracle x shape");
            std::transform(bits.begin(), bits.end(), x.begin(), bf16);
            const auto act = check_activation(d, p, std::span(x).first(cols));
            check(act.q == read<int8_t>(base.string() + ".a.i8.bin") &&
                  act.sums == read<int>(base.string() + ".sum_a_seg128.i32.bin"), "official A8 activation/sums");
            expected = read<float>(base.string() + ".y.f32.bin");
            expected_acc = read<int>(base.string() + ".acc.i32.bin");
        }
        check_dense(d, p, q, name, x, n, expected, expected_acc);
        if (v.layer == 0 && std::string_view(v.mapped) != "attn_gate") {
            constexpr size_t count = 128;
            std::vector<float> orig;
            if (!oracle.empty()) {
                const auto file_name = std::string("model__language_model__layers__0__linear_attn__") +
                    (std::string_view(v.mapped) == "ssm_out" ? "out_proj__weight.orig.f32.bin" : "in_proj_qkv__weight.orig.r0-127.f32.bin");
                orig = read<float>(oracle / "golden" / file_name);
                check(orig.size() >= count * cols, "oracle original weight shape");
                orig.resize(count * cols);
            } else {
                orig.resize(count * cols);
                for (size_t i = 0; i < count; ++i) decode_row(r, i, std::span(orig).subspan(i * cols, cols));
                reconstruct_original(file, r.name, 0, orig);
            }
            check_dequant(d.mat, orig, name);
        }
    }
}

void check_regressions() {
    // 1. Bounded host dequant callback refuses truncation and unbounded calls.
    {
        const auto raw = synthetic(4, 32, 64, 16, 16);
        std::vector<float> dst(32 * 64);
        dequantize_host_rows(GGML_FITQ_T4, raw.data(), raw.size(), dst.data(), 32, 64);
        bool threw = false;
        try { dequantize_host_rows(GGML_FITQ_T4, raw.data(), raw.size() - 1, dst.data(), 32, 64); }
        catch (const std::runtime_error &) { threw = true; }
        check(threw, "truncated FITQ host dequant must throw");
        threw = false;
        try { dequantize_host_rows(GGML_FITQ_T4, raw.data(), dst.data(), 32, 64); }
        catch (const std::runtime_error &) { threw = true; }
        check(threw, "unbounded dequantize_host_rows for FITQ must throw");
    }

    // 2. a8_input_key sharing behavior: unequal cols with equal sign_bytes must not collide.
    {
        auto raw16 = synthetic(4, 16, 16, 16, 1);
        auto raw32 = synthetic(4, 16, 32, 16, 1);
        std::fill_n(raw16.data() + sizeof(FitqMat), 4, char(0));
        std::fill_n(raw32.data() + sizeof(FitqMat), 4, char(0));
        const auto * wf4 = weight_format(GGML_FITQ_T4);
        const auto * wf2 = weight_format(GGML_FITQ_T2);
        const auto k16 = wf4->a8_input_key(raw16.data(), raw16.size());
        const auto k32 = wf4->a8_input_key(raw32.data(), raw32.size());
        check(!k16.empty() && !k32.empty() && k16 != k32, "cols=16 and cols=32 with same sign_bytes must have distinct keys");
        // Same cols, rot_in, and input signs across different codes/rows must share a key.
        auto raw32_t2 = synthetic(0, 32, 32, 16, 16);
        std::fill_n(raw32_t2.data() + sizeof(FitqMat), 4, char(0));
        check(wf2->a8_input_key(raw32_t2.data(), raw32_t2.size()) == k32,
              "matching cols/rot_in/signs across codes must share a8_input_key");
        // Truncated buffer or wrong format code returns empty key.
        check(wf4->a8_input_key(raw16.data(), sizeof(FitqMat) + 3).empty(), "truncated sign table must return empty key");
        check(wf4->a8_input_key(raw32_t2.data(), raw32_t2.size()).empty(), "mismatched code must return empty key");
    }

    // 3. Packed epilogue finite-result regression (no intermediate FP32 overflow before /256).
    {
        auto raw = synthetic(0, 16, 16, 16, 1); // T2, rot_in=16, rot_out=1
        FitqMat hdr{};
        std::memcpy(&hdr, raw.data(), sizeof hdr);
        hdr.unit = std::ldexp(1.0f, 110);
        std::memcpy(raw.data(), &hdr, sizeof hdr);
        std::fill_n(raw.data() + sizeof(FitqMat), hdr.sign_bytes, char(0));
        const uint16_t one_h = 0x3c00u; // FP16 1.0
        for (int r = 0; r < 16; ++r) std::memcpy(raw.data() + sizeof(FitqMat) + hdr.sign_bytes + 2 * r, &one_h, 2);
        std::fill_n(raw.data() + fitq_stream_offset(hdr, false), hdr.stream_bytes, char(0));

        const Payload p(raw);
        Record rec;
        rec.kind = "packed";
        rec.code = "t2";
        rec.shape = {16, 16};
        const auto q = stored_rows(rec, p.streams, 0, 16);
        // H_16 / 4 applied to [4, 0, ..., 0] yields rotated vector [1, 1, ..., 1].
        std::vector<float> x(16, 0.0f);
        x[0] = 4.0f;
        const Dense d(GGML_FITQ_T2, raw, 16, 16);
        const auto a = check_activation(d, p, x);
        const auto expected = reference(p, q, a, 16, 16, {});
        Device<float> dx(16), dy(16);
        dx.put(x);
        d.format.project_a8(d.mat, dx.get(), dy.get(), A8OutMode::F32, 1, nullptr);
        const auto got = dy.read(16);
        require_relative(got, expected, 7e-7, "T2 finite large-unit epilogue");
        std::printf("scaled_dot finite large-unit regression: y[0]=%.5e (PASS)\n", got[0]);
    }

    // 4. Alignment regressions: 4x16 sliced plain8 at n=64 (cuBLASLt 256B ws) and +4 offset activation buffer.
    {
        const auto raw = synthetic(7, 16, 16, 16, 1);
        const Dense d(GGML_FITQ_PLAIN8, raw, 16, 16);
        Mat slice = d.mat;
        slice.rows = 4;
        const int n = 64;
        const auto x = fixed_inputs(16, n);
        Device<float> dx(x.size()), y_ref(size_t(n) * 4), y_got(size_t(n) * 4);
        dx.put(x);
        for (int t = 0; t < n; ++t) {
            d.format.project_a8(slice, dx.get() + size_t(t) * 16, y_ref.get() + size_t(t) * 4, A8OutMode::F32, 1, nullptr);
        }
        const auto ref = y_ref.read(size_t(n) * 4);
        const size_t ws_bytes = d.format.a8_workspace_bytes(slice, n, false);
        Device<char> ws_buf(ws_bytes + 16);
        // Test with both default-aligned and +16-offset workspace.
        for (size_t off : {size_t(0), size_t(16)}) {
            d.format.project_a8(slice, dx.get(), y_got.get(), A8OutMode::F32, n, nullptr, ws_buf.get() + off, nullptr);
            const auto got = y_got.read(size_t(n) * 4);
            check(std::equal(got.begin(), got.end(), ref.begin(),
                             [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }),
                  "4x16 sliced plain8 n=64 cuBLASLt workspace alignment mismatch");
        }
        // Offset activation buffer (+4 bytes, valid 4B alignment, non-16B aligned for p8_gemv).
        const int n_small = 4;
        const size_t act_bytes = d.format.a8_act_bytes(16, n_small);
        Device<char> act_raw(act_bytes + 16);
        const A8Act act4 = d.format.a8_act_view(act_raw.get() + 4, 16, n_small);
        d.format.act_a8(slice, dx.get(), n_small, 16, act4, nullptr);
        const size_t small_ws = d.format.a8_workspace_bytes(slice, n_small, true);
        Device<char> sws(std::max<size_t>(1, small_ws));
        d.format.project_a8(slice, dx.get(), y_got.get(), A8OutMode::F32, n_small, nullptr,
                            small_ws ? sws.get() : nullptr, &act4);
        const auto got_off = y_got.read(size_t(n_small) * 4);
        check(std::equal(got_off.begin(), got_off.end(), ref.begin(),
                         [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }),
              "offset (+4B) activation buffer on p8_gemv differs");
        bool threw = false;
        try { (void) d.format.a8_act_view(act_raw.get() + 1, 16, 1); }
        catch (const std::runtime_error &) { threw = true; }
        check(threw, "misaligned (+1B) a8_act_view must throw");
        std::printf("alignment regressions (4x16 cuBLASLt 256B ws + offset act buffer): PASS\n");
    }

    // 5. Wide prefill grid.y > 65535 regression: rows=16, n=65536 matches two 32768-token calls.
    {
        constexpr int rows = 16, cols = 16, half_n = 32768, full_n = 65536;
        const auto raw = synthetic(4, rows, cols, 16, 16);
        const Dense d(GGML_FITQ_T4, raw, rows, cols);
        const auto x = fixed_inputs(cols, full_n);
        Device<float> dx(x.size()), y_full(size_t(full_n) * rows), y_split(size_t(full_n) * rows);
        dx.put(x);
        d.format.project_a8(d.mat, dx.get(), y_full.get(), A8OutMode::F32, full_n, nullptr, nullptr, nullptr);
        d.format.project_a8(d.mat, dx.get(), y_split.get(), A8OutMode::F32, half_n, nullptr, nullptr, nullptr);
        d.format.project_a8(d.mat, dx.get() + size_t(half_n) * cols, y_split.get() + size_t(half_n) * rows,
                            A8OutMode::F32, half_n, nullptr, nullptr, nullptr);
        const auto got = y_full.read(size_t(full_n) * rows);
        const auto exp = y_split.read(size_t(full_n) * rows);
        check(std::equal(got.begin(), got.end(), exp.begin(),
                         [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }),
              "wide prefill n=65536 differs from two 32768-token calls");
        std::printf("wide prefill grid.y regression (16x16, n=65536): PASS\n");
    }

    // 6. Exact workspace budget & zero-allocation CUDA graph capture/replay across all dense paths.
    auto check_graph_capture = [](const Dense & d, const Mat & m, int n, const std::string & label) {
        const auto x = fixed_inputs(m.cols, n);
        Device<float> dx(x.size()), y_eager(size_t(n) * m.rows), y_graph(size_t(n) * m.rows);
        dx.put(x);
        const size_t ws_bytes = d.format.a8_workspace_bytes(m, n, false);
        check(ws_bytes > 0, label + ": expected non-zero workspace budget");
        Device<char> ws(ws_bytes);
        // Warm up handles/heuristics before capture.
        d.format.project_a8(m, dx.get(), y_eager.get(), A8OutMode::F32, n, cudaStreamPerThread, ws.get(), nullptr);
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread));
        const auto eager = y_eager.read(size_t(n) * m.rows);

        cudaGraph_t graph = nullptr;
        check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        d.format.project_a8(m, dx.get(), y_graph.get(), A8OutMode::F32, n, cudaStreamPerThread, ws.get(), nullptr);
        check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        size_t count = 0;
        check_cuda(cudaGraphGetNodes(graph, nullptr, &count));
        std::vector<cudaGraphNode_t> nodes(count);
        check_cuda(cudaGraphGetNodes(graph, nodes.data(), &count));
        for (auto node : nodes) {
            cudaGraphNodeType ntype{};
            check_cuda(cudaGraphNodeGetType(node, &ntype));
            check(ntype != cudaGraphNodeTypeMemAlloc && ntype != cudaGraphNodeTypeMemFree,
                  label + ": captured graph contains allocation/free node despite exact workspace");
        }
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check_cuda(cudaMemset(y_graph.get(), 0, size_t(n) * m.rows * sizeof(float)));
        check_cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread));
        check_cuda(cudaGraphExecDestroy(exec));
        check_cuda(cudaGraphDestroy(graph));
        const auto replayed = y_graph.read(size_t(n) * m.rows);
        check(std::equal(replayed.begin(), replayed.end(), eager.begin(),
                         [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }),
              label + ": graph replay differs from eager");
    };
    {
        const auto raw_id1 = synthetic(7, 16, 16, 1, 1);
        const Dense d_id1(GGML_FITQ_PLAIN8, raw_id1, 16, 16);
        check_graph_capture(d_id1, d_id1.mat, 4, "capture identity rot_out=1");

        const auto raw_id16 = synthetic(7, 32, 32, 1, 16);
        const Dense d_id16(GGML_FITQ_PLAIN8, raw_id16, 32, 32);
        check_graph_capture(d_id16, d_id16.mat, 4, "capture identity rot_out=16");

        const auto raw_part = synthetic(7, 256, 144, 16, 128);
        const Dense d_part(GGML_FITQ_PLAIN8, raw_part, 256, 144);
        Mat slice = d_part.mat;
        slice.rows = 128;
        slice.p = static_cast<const char *>(d_part.mat.p) + d_part.format.row_bytes(144);
        slice.aux = static_cast<const char *>(d_part.mat.aux) + d_part.format.aux_row_bytes(144);
        check_graph_capture(d_part, slice, 9, "capture partial output-rotation block");

        const auto raw_t4 = synthetic(4, 64, 128, 64, 64);
        const Dense d_t4(GGML_FITQ_T4, raw_t4, 64, 128);
        check_graph_capture(d_t4, d_t4.mat, 1, "capture dense t4 n=1");
        check_graph_capture(d_t4, d_t4.mat, 64, "capture dense t4 n=64");

        // Monotonic workspace: sizing once for n=16 must cover split-K=4 at n=8 without OOB.
        const auto raw_mono = synthetic(4, 128, 4096, 128, 128);
        const Dense d_mono(GGML_FITQ_T4, raw_mono, 128, 4096);
        const size_t ws16 = d_mono.format.a8_workspace_bytes(d_mono.mat, 16, false);
        const size_t ws8 = d_mono.format.a8_workspace_bytes(d_mono.mat, 8, false);
        check(ws16 >= ws8 && ws8 > 0, "a8_workspace_bytes must be monotonic between n=8 and n=16");
        {
            const auto x8 = fixed_inputs(4096, 8);
            Device<float> dx(x8.size()), y_ref(size_t(8) * 128), y_ws(size_t(8) * 128);
            dx.put(x8);
            Device<char> ws(ws16);
            d_mono.format.project_a8(d_mono.mat, dx.get(), y_ref.get(), A8OutMode::F32, 8, nullptr);
            d_mono.format.project_a8(d_mono.mat, dx.get(), y_ws.get(), A8OutMode::F32, 8, nullptr, ws.get(), nullptr);
            check_cuda(cudaDeviceSynchronize());
            check(y_ref.read(size_t(8) * 128) == y_ws.read(size_t(8) * 128), "monotonic workspace reuse n=8 under n=16 failed");
        }

        // Passing no workspace inside graph capture must refuse instead of inserting cudaMallocAsync nodes.
        {
            const auto x1 = fixed_inputs(128, 1);
            Device<float> dx(x1.size()), dy(64);
            dx.put(x1);
            bool threw = false;
            check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            try {
                d_t4.format.project_a8(d_t4.mat, dx.get(), dy.get(), A8OutMode::F32, 1, cudaStreamPerThread);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            cudaGraph_t bad_graph = nullptr;
            (void)cudaStreamEndCapture(cudaStreamPerThread, &bad_graph);
            if (bad_graph) cudaGraphDestroy(bad_graph);
            cudaGetLastError();
            check(threw, "workspace-less FITQ A8 call must refuse inside CUDA graph capture");
        }
        std::printf("zero-alloc graph capture/replay with exact workspace (identity, partial, dense): PASS\n");
    }
}

} // namespace

#ifdef TQLLM_TEST_FITQ_LAYER
void check_fitq_mtp_kernels();
void check_fitq_layer(const char *);
void check_fitq_mtp_layer(const char *);
#endif

int main(int argc, char ** argv) try {
    if (!tqllm::device_caps().mma_m16n8 && !tqllm::device_caps().dp4a) tqllm::skip_test_without_mma("FITQ dense kernels");
    check(argc <= 2, "usage: test-fitq-kernels [oracle-directory]");
    check_small_input_rotations();
    check_rings();
    synthetic_check();
    check_regressions();
#ifdef TQLLM_TEST_FITQ_LAYER
    check_fitq_mtp_kernels();
#endif
    if (const char * model = std::getenv("FITQ_MODEL_DIR"); model && *model) {
        fs::path oracle = argc == 2 ? fs::path(argv[1]) : fs::path{};
        if (oracle.empty()) {
            if (const char * env_oracle = std::getenv("FITQ_GOLDEN_DIR"); env_oracle && *env_oracle) oracle = env_oracle;
        }
        real_check(model, oracle);
#ifdef TQLLM_TEST_FITQ_LAYER
        check_fitq_layer(model);
        check_fitq_mtp_layer(model);
#endif
    } else std::puts("FITQ_MODEL_DIR unset: real dense projections skipped");
    check_plain8_slice(128, 128, 128);
    check_plain8_slice(1, 13, 69);
    check_plain8_slice(128, 1, 128);
    check_plain8_slice(128, 0, 127);
    check_plain8_slice(128, 255, 1);
} catch (const std::exception & e) {
    std::fprintf(stderr, "fitq-kernels: %s\n", e.what());
    return 1;
}
