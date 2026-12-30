// AMD ROCm/HIP unit, graph-capture, and end-to-end NemoChonk parity tests for Q8_0 / Q8E dense weights.
#include "device_caps.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "graph_capture.hpp"
#include "hip_test_device.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_mini_model.hpp"
#include "os_file.hpp"
#include "quant_kernels.cuh"
#include "tqllm/model.hpp"
#include "weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace tqllm;
using nemochonk_cuda_test::DevBuf;
using nemochonk_cuda_test::max_diff;
using nemochonk_cuda_test::Rng;

namespace {

constexpr uint32_t kIdI8h = 1000u;
constexpr uint32_t kIdQ8e = 1020u;
constexpr float kMaxQ8Finite = 127.0f * 515.5f;

struct OwnedPool {
    std::vector<void *> ptrs;
    OwnedPool() = default;
    OwnedPool(const OwnedPool &) = delete;
    OwnedPool & operator=(const OwnedPool &) = delete;
    ~OwnedPool() {
        for (void * p : ptrs) {
            if (p) (void) cudaFree(p);
        }
    }
    void * alloc(size_t bytes) {
        ptrs.reserve(ptrs.size() + 1u);
        void * p = nullptr;
        CHECK(cudaMalloc(&p, std::max<size_t>(1u, bytes)) == cudaSuccess);
        ptrs.push_back(p);
        return p;
    }
    Upload uploader() {
        return [this](const void * data, size_t bytes) -> const void * {
            void * p = alloc(bytes);
            if (bytes && data) CHECK(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            return p;
        };
    }
};

struct ScopedStream {
    cudaStream_t s = nullptr;
    ScopedStream() { CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess); }
    ScopedStream(const ScopedStream &) = delete;
    ScopedStream & operator=(const ScopedStream &) = delete;
    ~ScopedStream() { if (s) (void) cudaStreamDestroy(s); }
};

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string & tag)
        : dir(std::filesystem::temp_directory_path() / (tag + std::to_string(tqllm::os::process_id()))) {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
    }
    ScopedTempDir(const ScopedTempDir &) = delete;
    ScopedTempDir & operator=(const ScopedTempDir &) = delete;
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

uint16_t hbits(__half h) {
    uint16_t u = 0;
    std::memcpy(&u, &h, 2u);
    return u;
}

float host_f16_to_f32(uint16_t bits) {
    __half h{};
    std::memcpy(&h, &bits, 2u);
    return __half2float(h);
}

uint16_t host_f32_to_f16_bits(float v) {
    return hbits(__float2half_rn(v));
}

std::vector<char> make_q8_0_raw(Rng & rng, int rows, int cols, std::vector<float> & ref_w, bool edge_blocks = false) {
    const int nb = cols / 32;
    std::vector<char> raw(size_t(rows) * size_t(nb) * 34u, 0);
    ref_w.resize(size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            char * blk = raw.data() + (size_t(r) * size_t(nb) + size_t(b)) * 34u;
            const bool is_zero = edge_blocks && r == 0 && b == 0;
            const bool is_min_i8 = edge_blocks && r == 0 && b == 1;
            const float d_in = is_zero ? 0.0f : (0.002f + float(rng.next() % 100u) * 0.0005f);
            const uint16_t db = host_f32_to_f16_bits(d_in);
            const float d = host_f16_to_f32(db);
            std::memcpy(blk, &db, 2u);
            for (int j = 0; j < 32; ++j) {
                const int8_t q = is_zero ? int8_t(0)
                               : (is_min_i8 && j == 0) ? int8_t(-128)
                               : int8_t(int(rng.next() % 256u) - 128);
                blk[2 + j] = char(q);
                ref_w[size_t(r) * size_t(cols) + size_t(b * 32 + j)] = float(q) * d;
            }
        }
    }
    return raw;
}

std::vector<float> ref_matvec(const std::vector<float> & w, const std::vector<__half> & xh, int rows, int cols, int n) {
    std::vector<float> out(size_t(n) * size_t(rows), 0.0f);
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int k = 0; k < cols; ++k) {
                acc += double(w[size_t(r) * size_t(cols) + size_t(k)]) *
                       double(__half2float(xh[size_t(c) * size_t(cols) + size_t(k)]));
            }
            out[size_t(c) * size_t(rows) + size_t(r)] = float(acc);
        }
    }
    return out;
}

void test_registry_and_caps() {
    const WeightFormat * f_q8 = weight_format(GGML_Q8_0);
    const WeightFormat * f_q8e = weight_format(kIdQ8e);
    CHECK(f_q8 != nullptr && f_q8e != nullptr);
    CHECK(weight_format(kIdI8h) == nullptr);  // HIP keeps compact Q8E directly, no dead I8H format
    CHECK(std::string(f_q8->name()) == "Q8_0");
    CHECK(std::string(f_q8e->name()) == "Q8E");
    CHECK(expert_weight_format(GGML_Q8_0) == f_q8e);
    CHECK(!f_q8e->has_gemm());
    CHECK(!f_q8e->has_expert_matvec());
    CHECK(!f_q8e->has_load_into() && !f_q8e->has_row_split_load_into());
    CHECK(f_q8e->has_matvec_ld());
    CHECK(f_q8e->dequant_rows_h_align() == 1);
    CHECK(f_q8e->row_bytes(-32) == 0u && f_q8e->aux_row_bytes(-32) == 0u);

    // Routed experts on Q8E must fail closed via check_expert_support().
    {
        bool threw = false;
        try {
            f_q8e->check_expert_support();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw);
    }

    // NemoChonk dense-quant capability checks on HIP: Off & Q8_0 allowed, Fp8 & NvFp4 refused.
    CHECK(nemochonk_can_dense_requant());
    nemochonk_require_dense_quant_caps(NemoChonkDenseQuant::Off);
    nemochonk_require_dense_quant_caps(NemoChonkDenseQuant::Q8_0);
    for (NemoChonkDenseQuant bad : {NemoChonkDenseQuant::Fp8, NemoChonkDenseQuant::NvFp4}) {
        bool threw = false;
        try {
            nemochonk_require_dense_quant_caps(bad);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw);
    }
    std::fprintf(stderr, "q8-hip: registry + fail-closed caps OK\n");
}

void test_dense_requant_from_fp() {
    Rng rng{0x9101u};
    const int rows = 131, cols = 320;
    auto vals = rng.vec(size_t(rows) * size_t(cols), 1.5f);
    // Row 0 blk 0: exact zero block.
    for (int j = 0; j < 32; ++j) vals[size_t(j)] = 0.0f;
    // Row 0 blk 1: scale == 1.0 (amax == 127) with half-way ties-to-even values (+/-0.5, +/-1.5, +/-2.5).
    for (int j = 0; j < 32; ++j) vals[32u + size_t(j)] = 0.0f;
    vals[32u + 0] = 127.0f;  vals[32u + 1] = -127.0f;
    vals[32u + 2] = 0.5f;    vals[32u + 3] = -0.5f;
    vals[32u + 4] = 1.5f;    vals[32u + 5] = -1.5f;
    vals[32u + 6] = 2.5f;    vals[32u + 7] = -2.5f;
    vals[32u + 8] = 3.5f;    vals[32u + 9] = -3.5f;
    // Row 0 blk 2: subnormal FP16 scale (~7.87e-7 < 6.1e-5).
    for (int j = 0; j < 32; ++j) vals[64u + size_t(j)] = (j == 0 ? 1e-4f : (j % 2 ? -5e-5f : 2.5e-5f));
    // Row 1 blk 0: symmetric normal extremes.
    vals[size_t(cols) + 0] = 3.75f;
    vals[size_t(cols) + 1] = -3.75f;

    for (bool src_bf16 : {true, false}) {
        std::vector<char> raw_fp(vals.size() * 2u);
        std::vector<float> src_exact(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            if (src_bf16) {
                const __nv_bfloat16 b = __float2bfloat16_rn(vals[i]);
                std::memcpy(raw_fp.data() + i * 2u, &b, 2u);
                src_exact[i] = __bfloat162float(b);
            } else {
                const __half h = __float2half_rn(vals[i]);
                std::memcpy(raw_fp.data() + i * 2u, &h, 2u);
                src_exact[i] = __half2float(h);
            }
        }

        OwnedPool pool;
        const Mat m = load_dense_requant(raw_fp.data(), src_bf16 ? GGML_BF16 : GGML_F16, rows, cols, /*dst_fmt=*/0,
                                         [&](size_t bytes) { return pool.alloc(bytes); }, nullptr);
        CHECK(m.type == kIdQ8e && m.fmt == weight_format(kIdQ8e) && m.rows == rows && m.cols == cols);

        std::vector<int8_t> got_q(size_t(rows) * size_t(cols));
        std::vector<__half> got_sc(size_t(rows) * size_t(cols / 32));
        CHECK(cudaMemcpy(got_q.data(), m.p, got_q.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(got_sc.data(), m.aux, got_sc.size() * sizeof(__half), cudaMemcpyDeviceToHost) == cudaSuccess);

        // Exact bit-for-bit verification against CPU IEEE-754 RNE block-32 requantization reference.
        const int nb = cols / 32;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float vv = std::clamp(src_exact[size_t(r) * size_t(cols) + size_t(b * 32 + j)],
                                                -kMaxQ8Finite, kMaxQ8Finite);
                    amax = std::max(amax, std::fabs(vv));
                }
                const __half exp_dh = __float2half_rn(amax / 127.0f);
                CHECK(hbits(got_sc[size_t(r) * size_t(nb) + size_t(b)]) == hbits(exp_dh));
                const float d = __half2float(exp_dh);
                const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float v = std::clamp(src_exact[size_t(r) * size_t(cols) + size_t(b * 32 + j)],
                                               -kMaxQ8Finite, kMaxQ8Finite);
                    const float scaled = std::clamp(v * inv, -127.0f, 127.0f);
                    const int q_ref = int(std::nearbyint(scaled));
                    const int q_got = int(got_q[size_t(r) * size_t(cols) + size_t(b * 32 + j)]);
                    CHECK(q_got == q_ref);
                }
            }
        }
        // Explicitly assert ties-to-even outputs on row 0 blk 1 (scale == 1.0): 0.5->0, 1.5->2, 2.5->2, 3.5->4.
        CHECK(got_q[32u + 2] == 0 && got_q[32u + 3] == 0);
        CHECK(got_q[32u + 4] == 2 && got_q[32u + 5] == -2);
        CHECK(got_q[32u + 6] == 2 && got_q[32u + 7] == -2);
        CHECK(got_q[32u + 8] == 4 && got_q[32u + 9] == -4);
    }

    // Exceptional-input boundedness: max F16 (+/-65504), large BF16 (+/-16777216), +/-Inf, NaN must NEVER produce
    // nonfinite scales, UB integer codes, or nonfinite dequantized FP16 weights.
    for (bool src_bf16 : {true, false}) {
        const int erows = 4, ecols = 64;
        std::vector<float> ev(size_t(erows) * size_t(ecols), 0.0f);
        ev[0] = 65504.0f; ev[1] = -65504.0f; ev[2] = 1000.0f;                          // row 0: max F16
        ev[ecols + 0] = src_bf16 ? 16777216.0f : 65504.0f; ev[ecols + 1] = -ev[ecols]; // row 1: large BF16
        ev[2 * ecols + 0] = std::numeric_limits<float>::infinity();
        ev[2 * ecols + 1] = -std::numeric_limits<float>::infinity();
        ev[2 * ecols + 2] = 12.0f;                                                      // row 2: +/-Inf
        ev[3 * ecols + 0] = std::numeric_limits<float>::quiet_NaN();
        ev[3 * ecols + 1] = 1.0f;                                                       // row 3: NaN + finite
        std::vector<char> raw_e(ev.size() * 2u);
        for (size_t i = 0; i < ev.size(); ++i) {
            if (src_bf16) {
                const __nv_bfloat16 b = __float2bfloat16_rn(ev[i]);
                std::memcpy(raw_e.data() + i * 2u, &b, 2u);
            } else {
                const __half h = __float2half_rn(ev[i]);
                std::memcpy(raw_e.data() + i * 2u, &h, 2u);
            }
        }
        OwnedPool pool;
        const Mat me = load_dense_requant(raw_e.data(), src_bf16 ? GGML_BF16 : GGML_F16, erows, ecols, 0,
                                          [&](size_t bytes) { return pool.alloc(bytes); }, nullptr);
        std::vector<__half> sc_e(size_t(erows) * size_t(ecols / 32));
        std::vector<int8_t> q_e(size_t(erows) * size_t(ecols));
        CHECK(cudaMemcpy(sc_e.data(), me.aux, sc_e.size() * sizeof(__half), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(q_e.data(), me.p, q_e.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (__half s : sc_e) {
            const float sf = __half2float(s);
            CHECK(std::isfinite(sf) && sf >= 0.0f && sf <= 515.5f);
        }
        CHECK(q_e[3 * ecols + 0] == 0 && q_e[3 * ecols + 1] == 127);
        DevBuf<__half> d_dq{size_t(erows) * size_t(ecols)};
        me.fmt->dequant_h(me, d_dq.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_dq = d_dq.download(size_t(erows) * size_t(ecols));
        for (__half hv : h_dq) CHECK(std::isfinite(__half2float(hv)));
    }

    // Chunked launch for rows > 65535 (r0 = 0 and r0 = 65535).
    {
        const int big_rows = 65540, big_cols = 64;
        std::vector<__nv_bfloat16> src_h(size_t(big_rows) * size_t(big_cols), __float2bfloat16_rn(0.0f));
        for (int r : {0, 65534, 65535, 65539}) {
            src_h[size_t(r) * size_t(big_cols) + 0] = __float2bfloat16_rn(127.0f);
            src_h[size_t(r) * size_t(big_cols) + 1] = __float2bfloat16_rn(float((r % 17) - 8));
        }
        DevBuf<__nv_bfloat16> d_src{src_h.size()};
        DevBuf<uint8_t> d_w{size_t(big_rows) * size_t(big_cols)};
        DevBuf<__half> d_sc{size_t(big_rows) * size_t(big_cols / 32)};
        d_src.upload(src_h);
        tqllm_cuda::dense_requant_from_fp(true, 0, d_src.p, d_w.p, d_sc.p, big_rows, big_cols, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto gw = d_w.download(size_t(big_rows) * size_t(big_cols));
        const auto gs = d_sc.download(size_t(big_rows) * size_t(big_cols / 32));
        for (int r : {0, 65534, 65535, 65539}) {
            CHECK(hbits(gs[size_t(r) * 2u]) == host_f32_to_f16_bits(1.0f));
            CHECK(int8_t(gw[size_t(r) * size_t(big_cols) + 0]) == 127);
            CHECK(int8_t(gw[size_t(r) * size_t(big_cols) + 1]) == int8_t((r % 17) - 8));
        }
    }

    // Refusal paths on dense_requant_from_fp: MXFP8/NVF4 throw runtime_error, bad args throw invalid_argument.
    for (int unsupported_fmt : {1, 2}) {
        bool threw = false;
        try {
            tqllm_cuda::dense_requant_from_fp(true, unsupported_fmt, nullptr, nullptr, nullptr, 32, 64, nullptr);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw);
    }
    for (auto && bad : std::vector<std::pair<int, int>>{{3, 64}, {0, 32}}) {
        bool threw = false;
        try {
            DevBuf<uint8_t> dummy{64};
            tqllm_cuda::dense_requant_from_fp(true, bad.first, dummy.p, dummy.p, dummy.p, 1, bad.second, nullptr);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw);
    }
    std::fprintf(stderr, "q8-hip: dense_requant_from_fp (exact RNE/ties/subnormal/overflow/rows>65535 + refusals) OK\n");
}

void test_dequant_and_loaders() {
    Rng rng{0x9202u};
    const WeightFormat * f_q8 = weight_format(GGML_Q8_0);
    const WeightFormat * f_q8e = weight_format(kIdQ8e);
    CHECK(f_q8 && f_q8e);

    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{17, 96}, {64, 1408}, {33, 4096}}) {
        std::vector<float> ref_w;
        const auto raw = make_q8_0_raw(rng, rows, cols, ref_w, /*edge_blocks=*/true);
        OwnedPool pool;
        const Mat m_q8e = f_q8e->load(raw, rows, cols, pool.uploader(), nullptr);
        const Mat m_q8 = f_q8->load(raw, rows, cols, pool.uploader(), nullptr);
        CHECK(m_q8e.type == kIdQ8e && m_q8e.fmt == f_q8e);
        CHECK(m_q8.type == kIdQ8e && m_q8.fmt == f_q8e);

        DevBuf<__half> d_dq_q8e{size_t(rows) * size_t(cols)};
        DevBuf<__half> d_dq_q8{size_t(rows) * size_t(cols)};
        f_q8e->dequant_h(m_q8e, d_dq_q8e.p, nullptr);
        f_q8e->dequant_h(m_q8, d_dq_q8.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_q8e = d_dq_q8e.download(size_t(rows) * size_t(cols));
        const auto h_q8 = d_dq_q8.download(size_t(rows) * size_t(cols));
        for (size_t i = 0; i < ref_w.size(); ++i) {
            const uint16_t exp = host_f32_to_f16_bits(ref_w[i]);
            CHECK(hbits(h_q8e[i]) == exp && hbits(h_q8[i]) == exp);
        }

        // row_range() + dequant_rows_h() into unaligned destination offset.
        const int r0 = rows / 3, nr = std::max(1, rows / 2);
        const Mat sub = f_q8e->row_range(m_q8e, r0, nr);
        CHECK(sub.rows == nr && sub.cols == cols && sub.fmt == f_q8e);
        DevBuf<__half> d_sub{size_t(nr) * size_t(cols) + 3u};
        DevBuf<__half> d_rr{size_t(nr) * size_t(cols)};
        CHECK(f_q8e->dequant_rows_h(m_q8e, d_sub.p + 1, r0, nr, nullptr));
        f_q8e->dequant_h(sub, d_rr.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto h_sub = d_sub.download(size_t(nr) * size_t(cols) + 3u);
        const auto h_rr = d_rr.download(size_t(nr) * size_t(cols));
        for (int r = 0; r < nr; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint16_t exp = host_f32_to_f16_bits(ref_w[size_t(r0 + r) * size_t(cols) + size_t(c)]);
                CHECK(hbits(h_sub[1u + size_t(r) * size_t(cols) + size_t(c)]) == exp);
                CHECK(hbits(h_rr[size_t(r) * size_t(cols) + size_t(c)]) == exp);
            }
        }
    }

    // Invalid-argument refusals on matvec / matvec_ld / dequant_h.
    {
        std::vector<float> ref_w;
        const auto raw = make_q8_0_raw(rng, 4, 64, ref_w);
        OwnedPool pool;
        const Mat m = f_q8e->load(raw, 4, 64, pool.uploader(), nullptr);
        DevBuf<__half> d_x{64};
        DevBuf<float> d_yf{4};
        DevBuf<__nv_bfloat16> d_yb{4};
        DevBuf<__half> d_dq{4u * 64u};
        auto expect_invalid = [](auto && fn) {
            bool threw = false;
            try { fn(); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw);
        };
        expect_invalid([&] { f_q8e->matvec_f32(m, d_x.p, d_yf.p, 0, nullptr); });
        expect_invalid([&] { (void) f_q8e->matvec_ld(m, d_x.p, d_yb.p, 1, 3, nullptr); });
        Mat bad_k = m;
        bad_k.cols = 48;
        expect_invalid([&] { f_q8e->matvec_f32(bad_k, d_x.p, d_yf.p, 1, nullptr); });
        expect_invalid([&] { f_q8e->dequant_h(bad_k, d_dq.p, nullptr); });
    }
    std::fprintf(stderr, "q8-hip: loaders (Q8_0/Q8E) + dequant_h / dequant_rows_h / row_range + invalid args OK\n");
}

void test_matvec_invariance_and_graph() {
    Rng rng{0x9303u};
    const WeightFormat * f_q8e = weight_format(kIdQ8e);
    CHECK(f_q8e != nullptr);

    struct Shape { int rows, cols, n; bool check_ld; bool check_unaligned; };
    // Covers: non-64 cols (96) + blockIdx.y>0 (n=35), splitk4 + blockIdx.y>0 (256x2048 n=35),
    // RDNA4 512m cliff shapes (509, 512, 2033, 2048, 2052, 4096), and LM-head rows=131072 (gx=32768->32776).
    const std::vector<Shape> shapes = {
        {37, 96, 35, true, true},
        {256, 2048, 35, true, true},
        {509, 2048, 4, true, false},
        {512, 2048, 4, true, false},
        {2033, 2048, 4, true, false},
        {2048, 4096, 4, true, false},
        {2052, 4096, 4, true, false},
        {4096, 4096, 2, true, false},
    };

    double worst_err = 0.0;
    for (const auto & sh : shapes) {
        std::vector<float> ref_w;
        const auto raw = make_q8_0_raw(rng, sh.rows, sh.cols, ref_w, sh.cols == 96);
        OwnedPool pool;
        const Mat m = f_q8e->load(raw, sh.rows, sh.cols, pool.uploader(), nullptr);

        const auto xf = rng.vec(size_t(sh.n) * size_t(sh.cols), 0.75f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);

        const auto ref = ref_matvec(ref_w, xh, sh.rows, sh.cols, sh.n);
        DevBuf<float> d_yf{size_t(sh.n) * size_t(sh.rows)};
        DevBuf<__nv_bfloat16> d_yb{size_t(sh.n) * size_t(sh.rows)};
        f_q8e->matvec_f32(m, d_x.p, d_yf.p, sh.n, nullptr);
        f_q8e->matvec(m, d_x.p, d_yb.p, sh.n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto yf = d_yf.download(ref.size());
        const auto yb = d_yb.download(ref.size());
        const double err = max_diff(yf, ref);
        worst_err = std::max(worst_err, err);
        CHECK(err < 5e-3);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(__bfloat16_as_ushort(yb[i]) == __bfloat16_as_ushort(__float2bfloat16_rn(yf[i])));
        }

        // Batch-width bit invariance across narrow launches (including every column of n=35 vs n=1/8/16).
        DevBuf<float> d_y1{size_t(sh.rows)};
        for (int c = 0; c < sh.n; c += (sh.n > 16 ? 1 : sh.n)) {
            f_q8e->matvec_f32(m, d_x.p + size_t(c) * size_t(sh.cols), d_y1.p, 1, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto y1 = d_y1.download(size_t(sh.rows));
            CHECK(std::memcmp(y1.data(), yf.data() + size_t(c) * size_t(sh.rows), size_t(sh.rows) * sizeof(float)) == 0);
        }
        if (sh.n >= 16) {
            for (int nw : {8, 16}) {
                DevBuf<float> d_yn{size_t(nw) * size_t(sh.rows)};
                f_q8e->matvec_f32(m, d_x.p, d_yn.p, nw, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto yn = d_yn.download(size_t(nw) * size_t(sh.rows));
                CHECK(std::memcmp(yn.data(), yf.data(), size_t(nw) * size_t(sh.rows) * sizeof(float)) == 0);
            }
        }

        if (sh.check_ld) {
            const int ldy = sh.rows + 17;
            const __nv_bfloat16 sentinel = __float2bfloat16_rn(-19.5f);
            std::vector<__nv_bfloat16> init_ld(size_t(sh.n) * size_t(ldy), sentinel);
            DevBuf<__nv_bfloat16> d_ld{init_ld.size()};
            d_ld.upload(init_ld);
            CHECK(f_q8e->matvec_ld(m, d_x.p, d_ld.p, sh.n, ldy, nullptr));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got_ld = d_ld.download(init_ld.size());
            for (int c = 0; c < sh.n; ++c) {
                for (int r = 0; r < sh.rows; ++r) {
                    CHECK(__bfloat16_as_ushort(got_ld[size_t(c) * size_t(ldy) + size_t(r)]) ==
                          __bfloat16_as_ushort(yb[size_t(c) * size_t(sh.rows) + size_t(r)]));
                }
                for (int r = sh.rows; r < ldy; ++r) {
                    CHECK(__bfloat16_as_ushort(got_ld[size_t(c) * size_t(ldy) + size_t(r)]) ==
                          __bfloat16_as_ushort(sentinel));
                }
            }
        }

        if (sh.check_unaligned) {
            // +1 half (2-byte offset): forces scalar path on non-splitk4 and disables splitk4 on wide-K shapes.
            DevBuf<__half> d_xu{xh.size() + 4u};
            CHECK(cudaMemcpy(d_xu.p + 1, xh.data(), xh.size() * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
            DevBuf<float> d_yu{ref.size()};
            f_q8e->matvec_f32(m, d_xu.p + 1, d_yu.p, sh.n, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto yu = d_yu.download(ref.size());
            if (sh.cols < 2048) {
                CHECK(std::memcmp(yu.data(), yf.data(), ref.size() * sizeof(float)) == 0);
            } else {
                CHECK(max_diff(yu, ref) < 5e-3);
            }
        }

        // HIP Graph capture + multi-replay on splitk4 shape (256x2048) using RAII capture_graph / GraphExec;
        // poison and verify BOTH matvec output AND dequant_h output on every replay.
        if (sh.rows == 256 && sh.cols == 2048) {
            DevBuf<__half> d_dq_ref{size_t(sh.rows) * size_t(sh.cols)};
            f_q8e->dequant_h(m, d_dq_ref.p, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto dq_ref = d_dq_ref.download(size_t(sh.rows) * size_t(sh.cols));

            ScopedStream st;
            DevBuf<float> d_yg{ref.size()};
            DevBuf<__half> d_dg{size_t(sh.rows) * size_t(sh.cols)};
            cudaGraph_t gr = capture_graph(st.s, [&] {
                f_q8e->matvec_f32(m, d_x.p, d_yg.p, sh.n, st.s);
                f_q8e->dequant_h(m, d_dg.p, st.s);
            });
            GraphExec gx(instantiate_graph(gr));
            for (int rep = 0; rep < 3; ++rep) {
                CHECK(cudaMemsetAsync(d_yg.p, 0xA5, ref.size() * sizeof(float), st.s) == cudaSuccess);
                CHECK(cudaMemsetAsync(d_dg.p, 0x5A, dq_ref.size() * sizeof(__half), st.s) == cudaSuccess);
                CHECK(cudaGraphLaunch(gx.get(), st.s) == cudaSuccess);
                CHECK(cudaStreamSynchronize(st.s) == cudaSuccess);
                const auto yg = d_yg.download(ref.size());
                const auto dg = d_dg.download(dq_ref.size());
                CHECK(std::memcmp(yg.data(), yf.data(), ref.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(dg.data(), dq_ref.data(), dq_ref.size() * sizeof(__half)) == 0);
            }
        }
    }

    // LM-head scale shape (rows=131072 -> gx=32768 -> padded 32776) with trailing canary rows.
    {
        const int rows = 131072, cols = 64, n = 2, ldy = rows + 16;
        std::vector<float> ref_w;
        const auto raw = make_q8_0_raw(rng, rows, cols, ref_w);
        OwnedPool pool;
        const Mat m = f_q8e->load(raw, rows, cols, pool.uploader(), nullptr);
        const auto xf = rng.vec(size_t(n) * size_t(cols), 0.75f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        DevBuf<__half> d_x{xh.size()};
        d_x.upload(xh);
        const __nv_bfloat16 sentinel = __float2bfloat16_rn(-11.25f);
        std::vector<__nv_bfloat16> init_ld(size_t(n) * size_t(ldy), sentinel);
        DevBuf<__nv_bfloat16> d_ld{init_ld.size()};
        d_ld.upload(init_ld);
        CHECK(f_q8e->matvec_ld(m, d_x.p, d_ld.p, n, ldy, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got = d_ld.download(init_ld.size());
        for (int c = 0; c < n; ++c) {
            for (int r : {0, 1, 65535, 65536, rows - 1}) {
                double acc = 0.0;
                for (int k = 0; k < cols; ++k) {
                    acc += double(ref_w[size_t(r) * size_t(cols) + size_t(k)]) *
                           double(__half2float(xh[size_t(c) * size_t(cols) + size_t(k)]));
                }
                const float g = __bfloat162float(got[size_t(c) * size_t(ldy) + size_t(r)]);
                const float rf = __bfloat162float(__float2bfloat16_rn(float(acc)));
                CHECK(std::fabs(g - rf) <= std::max(1e-2f, std::fabs(rf) * 2e-2f));
            }
            for (int r = rows; r < ldy; ++r) {
                CHECK(__bfloat16_as_ushort(got[size_t(c) * size_t(ldy) + size_t(r)]) == __bfloat16_as_ushort(sentinel));
            }
        }
    }
    std::fprintf(stderr, "q8-hip: matvec/matvec_ld/splitk4/multi-tile/cliff/LM-head/unaligned/graph OK (worst_err=%.6f)\n",
                 worst_err);
}

void test_nemochonk_dense_quant_q8_e2e() {
    using namespace nemochonk_test;
    ScopedTempDir tmp("tqllm_test_q8_hip_");

    constexpr int latent = 128, ff_exp = 256, ctx = 64;
    GgufWriter gw = mini_nemochonk(latent, ff_exp, ctx, [](GgufWriter & g, nemochonk_test::Rng & rng, const std::string & pl) {
        add_mxfp4_experts(g, rng, pl, latent, ff_exp);
    });
    const auto gguf_path = tmp.dir / "mini_q8_dq.gguf";
    gw.write(gguf_path.string());

    const GgufFile g = gguf_open(gguf_path.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);

    const std::vector<int32_t> ids = {3, 17, 5, 42, 9, 31, 12, 4, 22, 8, 19, 11, 7, 25, 51, 39, 14, 28, 6, 33};
    const std::vector<uint32_t> u_ids(ids.begin(), ids.end());
    NemoChonkCpuRef cpu_ref(g, cfg);
    const auto ref_logits = cpu_ref.forward_sequence(ids);
    const int V = cfg.vocab;

    auto cosine = [](const std::vector<float> & a, const std::vector<float> & b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
            dot += double(a[i]) * double(b[i]);
            na += double(a[i]) * double(a[i]);
            nb += double(b[i]) * double(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    };

    // 1. Compare --dense-quant off vs q8_0 vs auto (auto == q8_0 bit-for-bit, and q8_0 != off proves requant ran).
    EngineOptions opts_off;
    opts_off.fit = false;
    opts_off.fit_target_mb = 64;
    opts_off.dense_quant = "off";
    Model m_off(gguf_path.string(), "", uint32_t(ctx), 1, opts_off);

    EngineOptions opts_q8 = opts_off;
    opts_q8.dense_quant = "q8_0";
    Model m_q8(gguf_path.string(), "", uint32_t(ctx), 1, opts_q8);

    EngineOptions opts_auto = opts_off;
    opts_auto.dense_quant = "auto";
    Model m_auto(gguf_path.string(), "", uint32_t(ctx), 1, opts_auto);

    std::vector<float> lg_off, lg_q8, lg_auto;
    m_off.spec_begin(u_ids, 1u, 0);
    CHECK(m_off.first_logits(lg_off));
    (void) m_off.spec_finish();

    m_q8.spec_begin(u_ids, 1u, 0);
    CHECK(m_q8.first_logits(lg_q8));
    const auto spec_q8 = m_q8.spec_finish();

    m_auto.spec_begin(u_ids, 1u, 0);
    CHECK(m_auto.first_logits(lg_auto));
    const auto spec_auto = m_auto.spec_finish();

    CHECK(spec_q8.size() == 1u && spec_q8 == spec_auto);
    CHECK(lg_q8.size() == size_t(V) && lg_auto.size() == size_t(V) && lg_off.size() == size_t(V));
    CHECK(std::memcmp(lg_q8.data(), lg_auto.data(), lg_q8.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(lg_q8.data(), lg_off.data(), lg_q8.size() * sizeof(float)) != 0);

    std::vector<float> ref_last(ref_logits.end() - ptrdiff_t(V), ref_logits.end());
    const double cos_pf = cosine(ref_last, lg_q8);
    CHECK(cos_pf > 0.999);

    // 2. Direct engine with NemoChonkDenseQuant::Q8_0: incremental decode (20 steps) + HIP graph capture/replay + verify.
    auto eng = make_nemochonk_engine(g, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                     size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                     NemoChonkDenseQuant::Q8_0);
    std::vector<float> step_logits(size_t(u_ids.size()) * size_t(V));
    std::vector<uint32_t> q8_greedy(u_ids.size());
    for (size_t t = 0; t < u_ids.size(); ++t) {
        q8_greedy[t] = eng->step(u_ids[t], uint32_t(t), true, nullptr);
        CHECK(cudaMemcpy(step_logits.data() + t * size_t(V), eng->logits(), size_t(V) * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    const auto gs = nemochonk_decode_graph_stats(*eng);
    CHECK(gs.captures >= 1u && gs.replays > 0u);
    const double cos_dec = cosine(ref_logits, step_logits);
    CHECK(cos_dec > 0.999);
    std::vector<float> dec_last(step_logits.end() - ptrdiff_t(V), step_logits.end());
    const double pf_vs_dec = max_diff(dec_last, lg_q8);
    CHECK(pf_vs_dec < 0.05 && q8_greedy.back() == spec_q8[0]);

    // 3. 4-token verify + commit + continuation must agree with incremental decode.
    for (size_t t = 0; t < 6; ++t) (void) eng->step(u_ids[t], uint32_t(t), false, nullptr);
    uint32_t v_next[4] = {};
    eng->verify(u_ids.data() + 6, 4, 6u, v_next);
    for (int i = 0; i < 4; ++i) CHECK(v_next[i] == q8_greedy[size_t(6 + i)]);
    eng->commit(2);
    CHECK(eng->step(u_ids[8], 8u, true, nullptr) == q8_greedy[8]);
    CHECK(eng->step(u_ids[9], 9u, true, nullptr) == q8_greedy[9]);

    // 4. Stored GGML_Q8_0 dense tensors in a NemoChonk GGUF (loaded with --dense-quant off) match CPU ref.
    {
        GgufFile g_q8_stored = g;
        nemochonk_cuda_test::Rng qrng{0x9404u};
        for (const char * nm : {"output.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.2.attn_q.weight"}) {
            auto & t = g_q8_stored.tensors.at(nm);
            const int c_dim = int(t.ne[0]), r_dim = int(t.ne[1]);
            std::vector<float> unused_ref;
            auto raw = std::make_shared<std::vector<char>>(make_q8_0_raw(qrng, r_dim, c_dim, unused_ref));
            t.type = GGML_Q8_0;
            t.bytes = raw->size();
            t.make = [raw] { return *raw; };
        }
        NemoChonkCpuRef ref_st(g_q8_stored, cfg);
        const auto ref_st_logits = ref_st.forward_sequence(ids);
        auto eng_st = make_nemochonk_engine(g_q8_stored, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                            size_t(8) << 20, size_t(64) << 20, nullptr, 0, false, true, -1,
                                            NemoChonkDenseQuant::Off);
        std::vector<float> st_last(static_cast<size_t>(V));
        for (size_t t = 0; t < u_ids.size(); ++t) (void) eng_st->step(u_ids[t], uint32_t(t), t + 1 == u_ids.size(), nullptr);
        CHECK(cudaMemcpy(st_last.data(), eng_st->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        std::vector<float> ref_st_last(ref_st_logits.end() - ptrdiff_t(V), ref_st_logits.end());
        CHECK(cosine(ref_st_last, st_last) > 0.9999);
    }

    // 5. End-to-end load refusal for GGML_Q8_0 routed expert tensors on HIP (fail-closed).
    {
        GgufWriter gw_bad = mini_nemochonk(latent, ff_exp, ctx, [](GgufWriter & gw_e, nemochonk_test::Rng & rng, const std::string & pl) {
            auto make_exp_q8 = [&](int rows, int cols) {
                const size_t nb = size_t(MiniDims::n_exp) * size_t(rows) * size_t(cols / 32);
                std::vector<char> raw(nb * 34u, 0);
                for (size_t b = 0; b < nb; ++b) {
                    const uint16_t db = host_f32_to_f16_bits(0.01f);
                    std::memcpy(raw.data() + b * 34u, &db, 2u);
                    for (int j = 0; j < 32; ++j) raw[b * 34u + 2u + size_t(j)] = char(int8_t(int(rng.next_u32() % 255u) - 127));
                }
                return raw;
            };
            gw_e.add_tensor(pl + "ffn_up_exps.weight", GGML_Q8_0, {latent, ff_exp, MiniDims::n_exp}, make_exp_q8(ff_exp, latent));
            gw_e.add_tensor(pl + "ffn_down_exps.weight", GGML_Q8_0, {ff_exp, latent, MiniDims::n_exp}, make_exp_q8(latent, ff_exp));
        });
        const auto bad_path = tmp.dir / "mini_q8_exps_bad.gguf";
        gw_bad.write(bad_path.string());
        bool threw = false;
        try {
            Model m_bad(bad_path.string(), "", uint32_t(ctx), 1, opts_off);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
    }

    std::fprintf(stderr,
                 "q8-hip: NemoChonk --dense-quant q8_0 == auto != off + stored Q8_0 + Q8_0 expert refusal OK "
                 "(cos_pf=%.6f cos_dec=%.6f pf_vs_dec=%.5f graph=%llu/%llu)\n",
                 cos_pf, cos_dec, pf_vs_dec,
                 static_cast<unsigned long long>(gs.captures), static_cast<unsigned long long>(gs.replays));
}

}  // namespace

int main() {
    if (tqllm::hip_select_wave32_device() < 0) {
        std::puts("SKIP: no wave32 RDNA3/RDNA4 HIP device available");
        return 77;
    }

    test_registry_and_caps();
    test_dense_requant_from_fp();
    test_dequant_and_loaders();
    test_matvec_invariance_and_graph();
    test_nemochonk_dense_quant_q8_e2e();
    std::puts("PASS: q8-hip");
    return 0;
}
