#include "device_caps.hpp"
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

void check_dense(const Dense & d, const Payload & p, std::span<const uint8_t> q, const std::string & name,
                 std::span<const float> x, int widths, std::span<const float> golden = {}) {
    const auto & m = d.mat;
    const auto a = check_activation(d, p, x.first(m.cols));
    std::vector<uint8_t> neg(p.outputs.empty() ? 0 : m.rows);
    if (!neg.empty()) unpack_signs(p.outputs, neg);
    Device<float> in(x.size()), out(size_t(widths) * m.rows);
    Device<__nv_bfloat16> narrow(m.rows);
    in.put(x);
    d.format.matvec_a8_f32(m, in.get(), out.get(), 1, nullptr);
    const auto y = out.read(m.rows);
    const auto expected = reference(p, q, a, m.rows, m.cols, neg);
    double rel = 0, gemm_rel = 0;
    require_relative(y, expected, 7e-7, name + " matvec", &rel);
    if (!golden.empty()) {
        double oracle_error;
        require_relative(y, golden, 0x1p-20, name + " oracle", &oracle_error);
        std::printf("%s: external section 9.3 oracle %.3g max/peak (limit 2^-20)\n", name.c_str(), oracle_error);
    }
    d.format.matvec_a8(m, in.get(), narrow.get(), 1, nullptr);
    const auto b = narrow.read(m.rows);
    for (int r = 0; r < m.rows; ++r)
        if (std::bit_cast<uint16_t>(b[r]) != bf16_bits(y[r])) throw std::runtime_error(name + ": BF16 store");
    check_project_modes(d, in, y, 1, name);
    if (widths > 1) {
        std::vector<float> one;
        for (int n = 0; n < widths; ++n) {
            d.format.matvec_a8_f32(m, in.get() + size_t(n) * m.cols, out.get() + size_t(n) * m.rows, 1, nullptr);
        }
        one = out.read(size_t(widths) * m.rows);
        for (int n = 1; n <= widths; ++n) {
            check(d.format.gemm_a8_f32(m, in.get(), out.get(), n, nullptr), name + " GEMM dispatch");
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
            check(d.format.gemm_a8_f32(m, in65.get(), out65.get(), big, nullptr), name + " GEMM-65 dispatch");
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
        const auto key = d.format.a8_input_key(raw.data(), raw.size());
        check(key.size() == 1 + p.hdr.sign_bytes && uint8_t(key[0]) == p.hdr.rot_in_log2, "FITQ a8_input_key");
        auto q = stored_rows(r, p.streams, 0, rows);
        check_dense(d, p, q, names[code], fixed_inputs(cols, 32), 32);
    }
    for (int rot : {2048, 4096}) {
        constexpr int rows = 128;
        constexpr uint8_t code = 4;  // t4 with MTP-width input rotation
        const auto raw = synthetic(code, rows, rot, rot, 128);
        const Payload p({raw.data(), raw.size()});
        Record r;
        r.kind = "packed";
        r.code = names[code];
        r.shape = {rows, size_t(rot)};
        const Dense d(GGML_FITQ_T4, raw, rows, rot);
        auto q = stored_rows(r, p.streams, 0, rows);
        check_dense(d, p, q, "t4 rot_in=" + std::to_string(rot), fixed_inputs(rot, 5), 5);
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
        full_d.format.matvec_a8_f32(full_d.mat, in.get(), y_full.get(), 1, nullptr);
        sub_d.format.matvec_a8_f32(sub_d.mat, in.get(), y_sub.get(), 1, nullptr);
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
    d.format.matvec_a8_f32(d.mat, in.get(), y.get(), 1, nullptr);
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
    d.format.matvec_a8_f32(d.mat, in.get(), full.get(), 1, nullptr);
    d.format.matvec_a8_f32(slice, in.get(), out.get(), 1, nullptr);
    const auto all = full.read(rows);
    const auto part = out.read(count);
    const auto same_float = [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); };
    check(std::equal(part.begin(), part.end(), all.begin() + start, same_float), "plain8 sliced A8 output");
    Device<__nv_bfloat16> narrow(count);
    d.format.matvec_a8(slice, in.get(), narrow.get(), 1, nullptr);
    const auto narrow_part = narrow.read(count);
    for (int r = 0; r < count; ++r)
        check(std::bit_cast<uint16_t>(narrow_part[r]) == bf16_bits(all[start + r]), "plain8 sliced BF16 output");
    check(d.format.gemm_a8_f32(d.mat, in.get(), full.get(), tokens, nullptr) &&
          d.format.gemm_a8_f32(slice, in.get(), out.get(), tokens, nullptr), "plain8 sliced GEMM dispatch");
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
        if (!oracle.empty() && std::string_view(v.mapped) == "ssm_out") {
            const auto base = oracle / "golden" / "a8__dense_l0_out_proj";
            const auto bits = read<uint16_t>(base.string() + ".x.bf16.bin");
            check(bits.size() == size_t(cols), "oracle x shape");
            std::transform(bits.begin(), bits.end(), x.begin(), bf16);
            const auto act = check_activation(d, p, std::span(x).first(cols));
            check(act.q == read<int8_t>(base.string() + ".a.i8.bin") &&
                  act.sums == read<int>(base.string() + ".sum_a_seg128.i32.bin"), "official A8 activation/sums");
            expected = read<float>(base.string() + ".y.f32.bin");
        }
        check_dense(d, p, q, name, x, n, expected);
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

} // namespace

int main(int argc, char ** argv) try {
    tqllm::skip_test_without_mma("FITQ dense kernels");
    check(argc <= 2, "usage: test-fitq-kernels [oracle-directory]");
    check_small_input_rotations();
    check_rings();
    synthetic_check();
    if (const char * model = std::getenv("FITQ_MODEL_DIR"); model && *model) {
        fs::path oracle = argc == 2 ? fs::path(argv[1]) : fs::path{};
        if (oracle.empty()) {
            if (const char * env_oracle = std::getenv("FITQ_GOLDEN_DIR"); env_oracle && *env_oracle) oracle = env_oracle;
        }
        real_check(model, oracle);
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
