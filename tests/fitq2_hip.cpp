// AMD ROCm/HIP wave32 unit and parity tests for native FITQ 2.0 (all 16 codes, dense + routed experts + HIP graphs).
#include "engine.hpp"
#include "fitq2.hpp"
#include "fitq_codec.hpp"
#include "fitq_mat.hpp"
#include "fitq_v2.hpp"
#include "gguf.hpp"
#include "hip_test_device.hpp"
#include "moe_kernels.cuh"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_mini_model.hpp"
#include "os_file.hpp"
#include "quant_kernels.cuh"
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
#include <random>
#include <string>
#include <vector>

using namespace tqllm;
using namespace tqllm::fitq;

namespace {

void check(bool cond, const char * msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FITQ2 HIP CHECK FAILED at %s:%d: %s\n", __FILE__, line, msg);
        std::abort();
    }
}
#define CHK(c) check((c), #c, __LINE__)

void ck(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "FITQ2 HIP runtime error: %s\n", cudaGetErrorString(err));
        std::abort();
    }
}

template <class T>
struct DevBuf {
    T * p = nullptr;
    explicit DevBuf(size_t count) { ck(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T))); }
    ~DevBuf() { if (p) (void) cudaFree(p); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void put(const std::vector<T> & v) {
        if (!v.empty()) ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> out(count);
        if (count) ck(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

struct OwnedPool {
    std::vector<void *> ptrs;
    ~OwnedPool() { for (void * p : ptrs) (void) cudaFree(p); }
    Upload uploader() {
        return [this](const void * host, size_t bytes) -> const void * {
            void * d = nullptr;
            ck(cudaMalloc(&d, std::max<size_t>(16, bytes)));
            ptrs.push_back(d);
            if (bytes) ck(cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice));
            return d;
        };
    }
};

float code_unit(uint8_t code) {
    uint32_t bits = 0x3F800000u;
    switch (code) {
        case kFitqCodeFq0p5:  bits = 0x3F40BFF2u; break;
        case kFitqCodeFq0p75: bits = 0x3FA43882u; break;
        case kFitqCodeFq1:    bits = 0x3E56958Au; break;
        case kFitqCodeFq1p25: bits = 0x3E18AD25u; break;
        case kFitqCodeFq1p5:  bits = 0x3E19EED5u; break;
        case kFitqCodeFq1p75: bits = 0x3E24ED9Bu; break;
        case kFitqCodeFq2:    bits = 0x3E004030u; break;
        case kFitqCodeFq2p5:  bits = 0x3E05617Au; break;
        case kFitqCodeFq3:    bits = 0x3E18A01Cu; break;
        case kFitqCodeFq3p5:  bits = 0x3E14F4B8u; break;
        case kFitqCodeFq4:    bits = 0x3DF62ACFu; break;
        case kFitqCodeFq4p5:  bits = 0x3DFCE181u; break;
        case kFitqCodeFq5:    bits = 0x3D073D59u; break;
        case kFitqCodeFq5p5:  bits = 0x3D1DDC2Bu; break;
        case kFitqCodeFq6:    bits = 0x3D116618u; break;
        case kFitqCodePlain8: bits = 0x3F800000u; break;
        default: CHK(false); break;
    }
    float out = 1.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

std::vector<char> make_v2_payload(uint8_t code, int rows, int cols, bool rot_out, bool expert_slot, uint32_t seed,
                                  const std::vector<uint8_t> * fixed_in_signs = nullptr, bool rot_in = true) {
    std::mt19937 rng(seed);
    const bool plain8 = (code == kFitqCodePlain8);
    FitqMat hdr{};
    hdr.code = code;
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(cols);
    hdr.rot_in_log2 = rot_in ? 7 : 0;
    hdr.rot_out_log2 = rot_out ? 7 : 0;
    const uint8_t base_flags = plain8 ? kFitqV2Plain8Flags : kFitqV2Flags;
    hdr.flags = uint8_t(base_flags | (rot_in ? kFitqFlagInSign : 0u) | (rot_out ? kFitqFlagOutSign : 0u));
    hdr.sign_bytes = rot_in ? uint32_t(cols / 8) : 0u;
    hdr.row_scale_bytes = uint32_t(rows) * 4u;
    hdr.out_sign_bytes = rot_out ? uint32_t(rows / 8) : 0u;
    hdr.unit = code_unit(code);
    hdr.centre = fitq_code_centre(code);
    hdr.stream_bytes = uint32_t(size_t(rows / 16) * size_t(cols / 16) * fitq_tile_bytes(code));
    const size_t stream_off = fitq_stream_offset(hdr, false);
    const size_t total = expert_slot ? size_t(fitq2_slot_bytes(hdr)) : (stream_off + hdr.stream_bytes);
    hdr.slot_bytes = expert_slot ? uint32_t(total) : 0u;

    std::vector<char> raw(total, 0);
    std::memcpy(raw.data(), &hdr, sizeof hdr);
    size_t off = sizeof hdr;
    if (hdr.sign_bytes) {
        if (fixed_in_signs) {
            CHK(fixed_in_signs->size() == hdr.sign_bytes);
            std::memcpy(raw.data() + off, fixed_in_signs->data(), hdr.sign_bytes);
        } else {
            for (size_t i = 0; i < hdr.sign_bytes; ++i) raw[off + i] = char(rng() & 255u);
        }
    }
    off += hdr.sign_bytes;
    std::uniform_real_distribution<float> sdist(plain8 ? 0.002f : 0.05f, plain8 ? 0.015f : 0.35f);
    for (int r = 0; r < rows; ++r) {
        const float sc = sdist(rng);
        std::memcpy(raw.data() + off + size_t(r) * 4u, &sc, 4u);
    }
    off += hdr.row_scale_bytes;
    for (size_t i = 0; i < hdr.out_sign_bytes; ++i) raw[off + i] = char(rng() & 255u);
    off += hdr.out_sign_bytes;
    for (size_t i = 0; i < hdr.stream_bytes; ++i) raw[off + i] = char(rng() & 255u);
    return raw;
}

std::vector<char> pack_padded_bank(const std::vector<std::vector<char>> & raws, size_t slot_bytes) {
    std::vector<char> buf(raws.size() * slot_bytes, 0);
    for (size_t e = 0; e < raws.size(); ++e) {
        char * dst = buf.data() + e * slot_bytes;
        std::memcpy(dst, raws[e].data(), raws[e].size());
        FitqMat h{};
        std::memcpy(&h, dst, sizeof h);
        h.slot_bytes = uint32_t(slot_bytes);
        std::memcpy(dst, &h, sizeof h);
    }
    return buf;
}

std::vector<float> make_inputs(int cols, int tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> x(size_t(cols) * size_t(tokens));
    for (float & v : x) v = dist(rng);
    return x;
}

double max_abs_finite(const std::vector<float> & a, const std::vector<float> & b) {
    CHK(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    }
    return m;
}

std::vector<float> dense_cpu_ref(const std::vector<char> & raw, const std::vector<float> & x,
                                 int rows, int cols, int tokens) {
    std::vector<float> ref(size_t(tokens) * size_t(rows));
    for (int t = 0; t < tokens; ++t) {
        fitq2_a8_block128_matvec(raw, x.data() + size_t(t) * size_t(cols),
                                 ref.data() + size_t(t) * size_t(rows), rows, cols);
    }
    return ref;
}

std::vector<char> make_plain8_unit_payload(int rows, int cols, size_t & stream_off) {
    FitqMat hdr{};
    hdr.code = kFitqCodePlain8;
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(cols);
    hdr.flags = kFitqV2Plain8Flags;
    hdr.row_scale_bytes = uint32_t(rows) * 4u;
    hdr.unit = 1.0f;
    hdr.centre = fitq_code_centre(kFitqCodePlain8);
    hdr.stream_bytes = uint32_t(size_t(rows) * size_t(cols));
    stream_off = fitq_stream_offset(hdr, false);
    std::vector<char> raw(stream_off + hdr.stream_bytes, 0);
    std::memcpy(raw.data(), &hdr, sizeof hdr);
    const float one = 1.0f;
    for (int r = 0; r < rows; ++r) std::memcpy(raw.data() + sizeof hdr + size_t(r) * 4u, &one, 4u);
    return raw;
}

template <class Fn>
void capture_and_run_graph(Fn && fn) {
    cudaStream_t gs = nullptr;
    ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t gx = nullptr;
    ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
    fn(gs);
    ck(cudaStreamEndCapture(gs, &gr));
    ck(cudaGraphInstantiate(&gx, gr, 0));
    ck(cudaGraphLaunch(gx, gs));
    ck(cudaStreamSynchronize(gs));
    ck(cudaGraphExecDestroy(gx));
    ck(cudaGraphDestroy(gr));
    ck(cudaStreamDestroy(gs));
}

void test_dense_all_16_codes() {
    static constexpr uint8_t kCodes[] = {
        kFitqCodePlain8, kFitqCodeFq0p5, kFitqCodeFq0p75, kFitqCodeFq1,
        kFitqCodeFq1p25, kFitqCodeFq1p5, kFitqCodeFq1p75, kFitqCodeFq2,
        kFitqCodeFq2p5,  kFitqCodeFq3,   kFitqCodeFq3p5,  kFitqCodeFq4,
        kFitqCodeFq4p5,  kFitqCodeFq5,   kFitqCodeFq5p5,  kFitqCodeFq6,
    };

    double worst_dq = 0.0, worst_mv = 0.0;
    uint32_t seed = 1000u;
    for (uint8_t code : kCodes) {
        const uint32_t gtype = fitq2_dense_gguf_type(code);
        const WeightFormat * fmt = weight_format(gtype);
        CHK(fmt != nullptr && fmt->has_a8());

        // Test both rot_out=false and rot_out=true (and rot_in=false for plain8).
        const int rows = 256, cols = 512;
        for (bool rot_out : {false, true}) {
            const bool rot_in = (code == kFitqCodePlain8 && !rot_out) ? false : true;
            const auto raw = make_v2_payload(code, rows, cols, rot_out, false, seed++, nullptr, rot_in);
            OwnedPool pool;
            const Mat m = fmt->load(raw, rows, cols, pool.uploader(), nullptr);

            // 1. dequant_h parity vs CPU decode_mat_original
            std::vector<float> ref_w(size_t(rows) * size_t(cols));
            decode_mat_original(code, raw, rows, cols, ref_w.data());
            DevBuf<__half> d_dq{size_t(rows) * size_t(cols)};
            fmt->dequant_h(m, d_dq.p, nullptr);
            ck(cudaDeviceSynchronize());
            const auto got_dq_h = d_dq.get(size_t(rows) * size_t(cols));
            for (size_t i = 0; i < ref_w.size(); ++i) {
                const float g = __half2float(got_dq_h[i]);
                const float r = __half2float(__float2half_rn(ref_w[i]));
                CHK(std::isfinite(g));
                worst_dq = std::max(worst_dq, std::fabs(double(g) - double(r)));
            }
            CHK(worst_dq <= 2e-3);

            // 2. Dense project_a8 across n = 1, 2, 3, 4, 8 (decode) and n = 13, 35, 70 (WMMA prefill)
            const int max_n = 70;
            const auto x_all = make_inputs(cols, max_n, seed++);
            DevBuf<float> d_x{x_all.size()};
            d_x.put(x_all);

            const auto ref_y = dense_cpu_ref(raw, x_all, rows, cols, max_n);

            std::vector<float> y1_col0;
            for (int n : {1, 2, 3, 4, 8, 13, 35, 70}) {
                DevBuf<float> d_y{size_t(n) * size_t(rows)};
                const size_t ws_bytes = fmt->a8_workspace_bytes(m, n, false);
                DevBuf<char> d_ws{ws_bytes};
                fmt->project_a8(m, d_x.p, d_y.p, A8OutMode::F32, n, nullptr, ws_bytes ? d_ws.p : nullptr, nullptr);
                ck(cudaDeviceSynchronize());
                const auto got = d_y.get(size_t(n) * size_t(rows));
                std::vector<float> ref_sub(ref_y.begin(), ref_y.begin() + ptrdiff_t(size_t(n) * size_t(rows)));
                const double md = max_abs_finite(got, ref_sub);
                worst_mv = std::max(worst_mv, md);
                CHK(md < 5e-3);
                if (n == 1) {
                    y1_col0 = got;
                } else if (n <= 8) {
                    // Column 0 across 1..8 tokens must be BIT-IDENTICAL (decode == MTP verify!).
                    CHK(std::memcmp(y1_col0.data(), got.data(), size_t(rows) * sizeof(float)) == 0);
                }
            }
        }
    }

    // 3. Large-K split-K (cols = 4096, HIP splits = 4) + all 4 A8OutModes + shared A8Act + ClampedReluSqr + F16 matvec
    {
        const uint8_t code = kFitqCodeFq3p5;
        const WeightFormat * fmt = weight_format(GGML_FITQ2_FQ3P5);
        const int rows = 512, cols = 4096, n = 5;
        const auto raw = make_v2_payload(code, rows, cols, true, false, 7777u);
        OwnedPool pool;
        const Mat m = fmt->load(raw, rows, cols, pool.uploader(), nullptr);
        const auto x = make_inputs(cols, n, 8888u);
        DevBuf<float> d_x{x.size()};
        d_x.put(x);

        const auto ref_y = dense_cpu_ref(raw, x, rows, cols, n);

        // Shared A8Act path + F32 / BF16 / BF16AsF32 / F16FromBf16
        DevBuf<char> d_act_buf{fmt->a8_act_bytes(cols, n)};
        A8Act act = fmt->a8_act_view(d_act_buf.p, cols, n);
        fmt->act_a8(m, d_x.p, n, cols, act, nullptr);
        DevBuf<float> d_yf{size_t(n) * size_t(rows)}, d_ybf32{size_t(n) * size_t(rows)};
        DevBuf<__nv_bfloat16> d_yb{size_t(n) * size_t(rows)};
        DevBuf<__half> d_yh{size_t(n) * size_t(rows)};
        DevBuf<char> d_ws{fmt->a8_workspace_bytes(m, n, true)};
        fmt->project_a8(m, nullptr, d_yf.p, A8OutMode::F32, n, nullptr, d_ws.p, &act);
        fmt->project_a8(m, nullptr, d_yb.p, A8OutMode::BF16, n, nullptr, d_ws.p, &act);
        fmt->project_a8(m, nullptr, d_ybf32.p, A8OutMode::BF16AsF32, n, nullptr, d_ws.p, &act);
        fmt->project_a8(m, nullptr, d_yh.p, A8OutMode::F16FromBf16, n, nullptr, d_ws.p, &act);
        ck(cudaDeviceSynchronize());

        const auto gf = d_yf.get(size_t(n) * size_t(rows));
        const auto gb = d_yb.get(size_t(n) * size_t(rows));
        const auto gbf32 = d_ybf32.get(size_t(n) * size_t(rows));
        const auto gh = d_yh.get(size_t(n) * size_t(rows));
        CHK(max_abs_finite(gf, ref_y) < 1e-2);
        for (size_t i = 0; i < gf.size(); ++i) {
            const float rb = __bfloat162float(__float2bfloat16_rn(gf[i]));
            CHK(__bfloat162float(gb[i]) == rb);
            CHK(gbf32[i] == rb);
            CHK(__half2float(gh[i]) == __half2float(__float2half_rn(rb)));
        }

        // ClampedReluSqr pre-activation parity
        const float clamp = 16.0f;
        std::vector<float> x_act(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            float y = 0.0f;
            if (x[i] > 0.0f) { const float c = clamp * std::tanh(x[i] / clamp); y = c * c; }
            x_act[i] = y;
        }
        const auto ref_crs = dense_cpu_ref(raw, x_act, rows, cols, n);
        DevBuf<char> d_ws_full{fmt->a8_workspace_bytes(m, n, false)};
        CHK(fmt->project_a8_clamped_relu_sqr(m, d_x.p, d_yf.p, A8OutMode::F32, n, clamp, nullptr, d_ws_full.p));
        ck(cudaDeviceSynchronize());
        CHK(max_abs_finite(d_yf.get(size_t(n) * size_t(rows)), ref_crs) < 5e-2);

        // HIP graph capture & replay of dense project_a8 with pre-sized workspace -> bit-identical to eager!
        DevBuf<float> d_yg{size_t(n) * size_t(rows)};
        capture_and_run_graph([&](cudaStream_t gs) {
            fmt->project_a8(m, nullptr, d_yg.p, A8OutMode::F32, n, gs, d_ws.p, &act);
        });
        const auto gg = d_yg.get(size_t(n) * size_t(rows));
        CHK(std::memcmp(gf.data(), gg.data(), gf.size() * sizeof(float)) == 0);
    }

    // 3b. Exercise exact KW=2 (nb <= 10 * splits) vs KW=4 (nb > 10 * splits) boundary, plain8 WMMA
    //     nb%4={1,2,3} tails, fused/non-fused, uneven split-K, half-integer centre (fq4),
    //     all MaxTok transitions n={1..8}, poisoned d_y + d_ws, and bitwise column parity including token 7.
    {
        static constexpr struct {
            uint8_t code; int rows; int cols; bool rot_out; int expect_splits;
        } kDecodeCases[] = {
            {kFitqCodeFq3p5,  256, 1280, false, 1},  // nb=10, splits=1 -> KW=2 fused
            {kFitqCodeFq3p5,  256, 1280, true,  1},  // nb=10, splits=1 -> KW=2 non-fused
            {kFitqCodeFq3p5,  256, 1408, false, 1},  // nb=11, splits=1 -> KW=4 fused (boundary +1)
            {kFitqCodeFq4,    256, 1408, false, 1},  // nb=11, splits=1 -> KW=4 fused + kHasCentre (act.sum) + BF16
            {kFitqCodeFq3p5,  256, 1408, true,  1},  // nb=11, splits=1 -> KW=4 non-fused
            {kFitqCodeFq3p5,  256, 2560, false, 2},  // nb=20, splits=2 (nb/sp=10) -> KW=2 split-K unrotated
            {kFitqCodeFq3p5,  256, 2432, true,  2},  // nb=19, splits=2 (uneven)   -> KW=2 split-K rotated
            {kFitqCodeFq3p5,  256, 2688, false, 2},  // nb=21, splits=2 (boundary +1, uneven) -> KW=4 split-K unrotated
            {kFitqCodeFq4,    256, 2688, true,  2},  // nb=21, splits=2 (kHasCentre, uneven)  -> KW=4 split-K rotated
            {kFitqCodeFq5,    256, 1280, false, 1},  // nb=10, splits=1 (kHasCentre, fine=3)  -> KW=2 fused + modes
            {kFitqCodeFq5,    256, 2688, true,  2},  // nb=21, splits=2 (kHasCentre, uneven)  -> KW=4 split-K rotated
            {kFitqCodeFq5,    256, 4096, false, 8},  // rows<=256, cols=4096 -> HIP splits=8
            {kFitqCodeFq5,   1024, 4096, false, 4},  // rows=1024, cols=4096 -> HIP splits=4
            {kFitqCodeFq5,   2048, 4096, false, 1},  // rows>=2048, cols=4096 -> HIP splits=1 fused + modes + null ws
            {kFitqCodeFq5,   2048, 4096, true,  1},  // rows>=2048, cols=4096 -> HIP splits=1 rotated
            {kFitqCodeFq6,    256, 1408, false, 1},  // nb=11, splits=1 (!kHasCentre, fine=4) -> KW=4 fused + null sum
            {kFitqCodePlain8, 256, 640,  false, 1},  // nb=5  (nb%4=1 tail), plain8 fused
            {kFitqCodePlain8, 256, 1280, false, 1},  // nb=10 (nb%4=2, 3 iters/K-warp), plain8 fused + modes
            {kFitqCodePlain8, 256, 1408, true,  1},  // nb=11 (nb%4=3, 3 iters/K-warp), plain8 rotated
        };
        auto run_ref1 = [](const WeightFormat * f, const Mat & mat, const float * d_xp, int n) {
            const size_t elems = size_t(n) * size_t(mat.rows), ws_b = f->a8_workspace_bytes(mat, 1, false);
            DevBuf<float> d_y{elems};
            ck(cudaMemset(d_y.p, 0xff, elems * sizeof(float)));
            DevBuf<char> d_ws{ws_b};
            for (int t = 0; t < n; ++t) {
                if (ws_b) ck(cudaMemset(d_ws.p, 0xff, ws_b));
                f->project_a8(mat, d_xp + size_t(t) * size_t(mat.cols), d_y.p + size_t(t) * size_t(mat.rows),
                              A8OutMode::F32, 1, nullptr, ws_b ? d_ws.p : nullptr, nullptr);
            }
            ck(cudaDeviceSynchronize());
            return d_y.get(elems);
        };
        uint32_t kseed = 9100u;
        for (const auto & tc : kDecodeCases) {
            const WeightFormat * fmt = weight_format(fitq2_dense_gguf_type(tc.code));
            CHK(fmt != nullptr);
            const auto raw = make_v2_payload(tc.code, tc.rows, tc.cols, tc.rot_out, false, kseed++);
            OwnedPool pool;
            const Mat m = fmt->load(raw, tc.rows, tc.cols, pool.uploader(), nullptr);
            const auto x_all = make_inputs(tc.cols, 8, kseed++);
            DevBuf<float> d_x{x_all.size()};
            d_x.put(x_all);

            const auto ref_y = dense_cpu_ref(raw, x_all, tc.rows, tc.cols, 8);
            auto run_f32 = [&](const float * x_ptr, int n) {
                CHK(v2_dense_decode_splits(tc.rows, tc.cols, n, tc.code == kFitqCodePlain8) == tc.expect_splits);
                const size_t y_elems = size_t(n) * size_t(tc.rows);
                DevBuf<float> d_y{y_elems};
                ck(cudaMemset(d_y.p, 0xff, y_elems * sizeof(float)));
                const size_t ws_bytes = fmt->a8_workspace_bytes(m, n, false);
                DevBuf<char> d_ws{ws_bytes};
                if (ws_bytes) ck(cudaMemset(d_ws.p, 0xff, ws_bytes));
                fmt->project_a8(m, x_ptr, d_y.p, A8OutMode::F32, n, nullptr, ws_bytes ? d_ws.p : nullptr, nullptr);
                ck(cudaDeviceSynchronize());
                return d_y.get(y_elems);
            };

            // Independent standalone n=1 reference across all 8 tokens.
            const auto ref_n1 = run_ref1(fmt, m, d_x.p, 8);
            for (int n : {1, 2, 3, 4, 5, 6, 7, 8}) {
                const auto got = run_f32(d_x.p, n);
                std::vector<float> ref_sub(ref_y.begin(), ref_y.begin() + ptrdiff_t(size_t(n) * size_t(tc.rows)));
                CHK(max_abs_finite(got, ref_sub) < 1e-2);
                // Every column (including col 7 on KW=2's 2nd reduction iter) must match standalone n=1 bit-for-bit.
                CHK(std::memcmp(ref_n1.data(), got.data(), size_t(n) * size_t(tc.rows) * sizeof(float)) == 0);
            }
            const bool plain8_1280 = (tc.code == kFitqCodePlain8 && !tc.rot_out && tc.cols == 1280);
            if (!tc.rot_out && tc.expect_splits == 1 &&
                (plain8_1280 || tc.code == kFitqCodeFq4 || tc.code == kFitqCodeFq5)) {
                // Fused multi-token non-F32 output modes (n=5 for fq4, n=6 for fq5/plain8) vs independent n=1.
                const size_t n_m = (tc.code == kFitqCodeFq4) ? 5u : 6u, elems = n_m * size_t(tc.rows);
                for (A8OutMode mode : {A8OutMode::BF16, A8OutMode::BF16AsF32, A8OutMode::F16FromBf16}) {
                    const size_t elem_b = a8_out_elem_bytes(mode), ws_b = fmt->a8_workspace_bytes(m, int(n_m), false);
                    DevBuf<char> d_ym{elems * elem_b}, d_ws{ws_b};
                    ck(cudaMemset(d_ym.p, 0xff, elems * elem_b));
                    if (ws_b) ck(cudaMemset(d_ws.p, 0xff, ws_b));
                    fmt->project_a8(m, d_x.p, d_ym.p, mode, int(n_m), nullptr, ws_b ? d_ws.p : nullptr, nullptr);
                    ck(cudaDeviceSynchronize());
                    const auto got_b = d_ym.get(elems * elem_b);
                    for (size_t i = 0; i < elems; ++i) {
                        const __nv_bfloat16 bf = __float2bfloat16_rn(ref_n1[i]);
                        if (mode == A8OutMode::BF16) CHK(std::memcmp(got_b.data() + i * 2u, &bf, 2u) == 0);
                        else if (mode == A8OutMode::BF16AsF32) {
                            const float e = __bfloat162float(bf);
                            CHK(std::memcmp(got_b.data() + i * 4u, &e, 4u) == 0);
                        } else {
                            const __half e = __float2half_rn(__bfloat162float(bf));
                            CHK(std::memcmp(got_b.data() + i * 2u, &e, 2u) == 0);
                        }
                    }
                }
            }
            if (plain8_1280) {
                // Direct tile=8 multi-tile (tokens=9, blockIdx.y>0) + 4B-misaligned weight fallback (w_vec16=false).
                const int n9 = 9;
                const auto x9 = make_inputs(tc.cols, n9, kseed++);
                DevBuf<float> d_x9{x9.size()}, d_y9{size_t(n9) * size_t(tc.rows)};
                d_x9.put(x9);
                DevBuf<char> d_act9{fmt->a8_act_bytes(tc.cols, n9)};
                A8Act act9 = fmt->a8_act_view(d_act9.p, tc.cols, n9);
                fmt->act_a8(m, d_x9.p, n9, tc.cols, act9, nullptr);
                const size_t w_bytes = size_t(tc.rows) * size_t(tc.cols);
                DevBuf<char> d_wpad{w_bytes + 4u};
                ck(cudaMemcpy(d_wpad.p + 4, m.p, w_bytes, cudaMemcpyDeviceToDevice));
                Mat m_unaligned = m;
                m_unaligned.p = d_wpad.p + 4;
                v2_mma_plain8(m_unaligned, act9, n9, 8, 1, nullptr, d_y9.p, A8OutMode::F32, nullptr);
                ck(cudaDeviceSynchronize());
                const auto y9 = d_y9.get(size_t(n9) * size_t(tc.rows)), r9 = run_ref1(fmt, m, d_x9.p, n9);
                CHK(std::memcmp(y9.data(), r9.data(), r9.size() * sizeof(float)) == 0);
            }
            if (tc.code == kFitqCodeFq6) {
                // !kHasCentre (fq6, KW=4): null act.sum must never be dereferenced and must match standalone n=1.
                const int n6 = 6;
                DevBuf<char> d_act6{fmt->a8_act_bytes(tc.cols, n6)};
                A8Act act6 = fmt->a8_act_view(d_act6.p, tc.cols, n6);
                fmt->act_a8(m, d_x.p, n6, tc.cols, act6, nullptr);
                act6.sum = nullptr;
                DevBuf<float> d_y6{size_t(n6) * size_t(tc.rows)};
                ck(cudaMemset(d_y6.p, 0x5A, size_t(n6) * size_t(tc.rows) * sizeof(float)));
                v2_mma_fq6(m, act6, n6, 8, 1, nullptr, d_y6.p, A8OutMode::F32, nullptr);
                ck(cudaDeviceSynchronize());
                const auto y6 = d_y6.get(size_t(n6) * size_t(tc.rows));
                CHK(std::memcmp(y6.data(), ref_n1.data(), y6.size() * sizeof(float)) == 0);
            }
            if (tc.rows == 2048 && !tc.rot_out) {
                // Zero-workspace fused shared_act under HIP graph capture: Scratch throws if need != 0.
                DevBuf<char> d_a{fmt->a8_act_bytes(tc.cols, 4)};
                DevBuf<float> d_yn{4u * size_t(tc.rows)};
                A8Act a = fmt->a8_act_view(d_a.p, tc.cols, 4);
                fmt->act_a8(m, d_x.p, 4, tc.cols, a, nullptr);
                ck(cudaDeviceSynchronize());
                for (int n : {2, 3, 4}) {
                    const size_t ne = size_t(n) * size_t(tc.rows);
                    ck(cudaMemset(d_yn.p, 0x5A, ne * sizeof(float)));
                    capture_and_run_graph([&](cudaStream_t gs) {
                        fmt->project_a8(m, nullptr, d_yn.p, A8OutMode::F32, n, gs, nullptr, &a);
                    });
                    CHK(std::memcmp(d_yn.get(ne).data(), ref_n1.data(), ne * sizeof(float)) == 0);
                }
            }
        }

        // 3c. Packed WMMA decode edges: short-K idle K-warp (nb=1, KW=2), empty split (splits=2 > nb=1),
        //     multi-tile n=9 (n_tok=1 tail) & n=14 (n_tok=6 -> load_x1 + 2nd KW=2 reduction iter on token0=8),
        //     +4B-aligned act.q, and trailing poisoned act.{q,amax,sum} + 0x5A output tail canary.
        const WeightFormat * fq5 = weight_format(GGML_FITQ2_FQ5);
        OwnedPool pool;
        const int rows = 128, cols1 = 128, n14 = 14, n9 = 9;
        const size_t y14_e = size_t(n14) * size_t(rows), y14_b = y14_e * sizeof(float);
        const size_t y9_e = size_t(n9) * size_t(rows), y9_b = y9_e * sizeof(float);
        const auto raw5 = make_v2_payload(kFitqCodeFq5, rows, cols1, false, false, 9801u);
        const Mat m5 = fq5->load(raw5, rows, cols1, pool.uploader(), nullptr);
        const auto x14 = make_inputs(cols1, n14, 9802u);
        DevBuf<float> d_x14{x14.size()}, d_yf{y14_e}, d_acc9{2u * y9_e}, d_ys9{y9_e};
        d_x14.put(x14);
        const auto ref14 = run_ref1(fq5, m5, d_x14.p, n14);
        DevBuf<char> d_act_u{fq5->a8_act_bytes(cols1, n14) + 4u};
        A8Act act_u = fq5->a8_act_view(d_act_u.p + 4, cols1, n14);
        fq5->act_a8(m5, d_x14.p, n14, cols1, act_u, nullptr);
        ck(cudaMemset(d_yf.p, 0x5A, y14_b));
        v2_mma_fq5(m5, act_u, n14, 8, 1, nullptr, d_yf.p, A8OutMode::F32, nullptr);
        ck(cudaDeviceSynchronize());
        CHK(std::memcmp(d_yf.get(y14_e).data(), ref14.data(), y14_b) == 0);
        ck(cudaMemset(d_yf.p, 0x5A, y14_b));
        ck(cudaMemset(d_acc9.p, 0xFF, 2u * y9_b));
        v2_mma_fq5(m5, act_u, n9, 8, 1, nullptr, d_yf.p, A8OutMode::F32, nullptr);
        v2_mma_fq5(m5, act_u, n9, 8, 2, d_acc9.p, nullptr, A8OutMode::F32, nullptr);
        v2_epilogue(m5, d_acc9.p, d_ys9.p, A8OutMode::F32, n9, 2, nullptr);
        ck(cudaDeviceSynchronize());
        CHK(std::memcmp(d_yf.get(y9_e).data(), ref14.data(), y9_b) == 0);
        CHK(std::memcmp(d_ys9.get(y9_e).data(), ref14.data(), y9_b) == 0);

        for (int nt : {5, 3, 2}) {
            ck(cudaMemset(act_u.q + size_t(nt) * size_t(cols1), 0x7F, size_t(n14 - nt) * size_t(cols1)));
            ck(cudaMemset(act_u.amax + size_t(nt), 0xFF, size_t(n14 - nt) * sizeof(float)));
            ck(cudaMemset(act_u.sum + size_t(nt), 0x3F, size_t(n14 - nt) * sizeof(int)));
            ck(cudaMemset(d_yf.p, 0x5A, y14_b));
            v2_mma_fq5(m5, act_u, nt, 8, 1, nullptr, d_yf.p, A8OutMode::F32, nullptr);
            ck(cudaDeviceSynchronize());
            const auto gt = d_yf.get(y14_e);
            const size_t act_b = size_t(nt) * size_t(rows) * sizeof(float);
            const auto * gb = reinterpret_cast<const uint8_t *>(gt.data());
            CHK(std::memcmp(gb, ref14.data(), act_b) == 0);
            for (size_t i = act_b; i < y14_b; ++i) CHK(gb[i] == 0x5Au);
        }

        // 3d. HIP dense split-K planner boundaries (rows <= 256 -> 8, 256 < rows < 2048 -> 4, rows >= 2048 -> 1).
        CHK(v2_dense_decode_splits(256, 4096, 1, false) == 8 && v2_dense_decode_splits(384, 4096, 1, false) == 4 &&
            v2_dense_decode_splits(512, 4096, 2, false) == 4 && v2_dense_decode_splits(1024, 5632, 3, false) == 4 &&
            v2_dense_decode_splits(1536, 4096, 4, false) == 4 && v2_dense_decode_splits(2048, 4096, 4, false) == 1 &&
            v2_dense_decode_splits(15360, 5632, 8, false) == 1 && v2_dense_decode_splits(256, 2048, 2, false) == 2 &&
            v2_dense_decode_splits(256, 4096, 9, false) == 1 && v2_dense_decode_splits(256, 4096, 2, true) == 1);
    }

    // 4. Exact non-contracted FP32 accumulation regression (PLAIN8 128x640, [1,128,128,128,255], x=128 -> exact 0.0)
    //    Would produce ~-0.00775 if Clang/HIP contracted __fadd_rn(__fmul_rn(...)) into v_fmac_f32!
    {
        const WeightFormat * fmt = weight_format(GGML_FITQ2_PLAIN8);
        const int rows = 128, cols = 640;
        size_t stream_off = 0u;
        auto raw = make_plain8_unit_payload(rows, cols, stream_off);
        static constexpr uint8_t kBlkByte[5] = {1u, 128u, 128u, 128u, 255u};
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < 5; ++b) {
                std::memset(raw.data() + stream_off + size_t(r) * size_t(cols) + size_t(b * 128), kBlkByte[b], 128u);
            }
        }
        OwnedPool pool;
        const Mat m = fmt->load(raw, rows, cols, pool.uploader(), nullptr);
        const std::vector<float> x(size_t(cols) * 10u, 128.0f);
        DevBuf<float> d_x{x.size()}, d_y{size_t(rows) * 10u};
        d_x.put(x);
        // Check decode (n=1), multi-token tile=8 WMMA (n=2,4,6,8), and prefill (n=10).
        for (int n : {1, 2, 4, 6, 8, 10}) {
            DevBuf<char> d_ws{fmt->a8_workspace_bytes(m, n, false)};
            fmt->project_a8(m, d_x.p, d_y.p, A8OutMode::F32, n, nullptr, d_ws.p, nullptr);
            ck(cudaDeviceSynchronize());
            const auto got = d_y.get(size_t(n) * size_t(rows));
            for (float v : got) CHK(v == 0.0f);
        }
    }

    // 5. Short-K warp-skip (cols=128), plain8 rot_in/rot_out variants, uneven dense split-K (cols=2176, nb=17),
    //    and unaligned pointer scalar fallbacks (input/output/act.q misaligned by 4 B).
    {
        for (uint8_t code : {kFitqCodePlain8, kFitqCodeFq3p5}) {
            const WeightFormat * fmt = weight_format(fitq2_dense_gguf_type(code));
            for (int cols : {128, 2176}) {
                const bool rot_in = (code == kFitqCodePlain8) ? (cols == 128) : true;
                const bool rot_out = (code == kFitqCodePlain8) ? (cols != 128) : false;
                const int rows = 128, n = 10;
                const auto raw = make_v2_payload(code, rows, cols, rot_out, false, seed++, nullptr, rot_in);
                OwnedPool pool;
                const Mat m = fmt->load(raw, rows, cols, pool.uploader(), nullptr);
                const auto x = make_inputs(cols, n, seed++);
                const auto ref = dense_cpu_ref(raw, x, rows, cols, n);
                // Misalign input & output by +1 float (4B, not 16B) and act buffer by +4B to exercise scalar fallbacks
                DevBuf<float> d_x_pad{x.size() + 1u}, d_y_pad{size_t(n) * size_t(rows) + 1u};
                ck(cudaMemcpy(d_x_pad.p + 1, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
                DevBuf<char> d_act_pad{fmt->a8_act_bytes(cols, n) + 4u};
                A8Act act_unaligned = fmt->a8_act_view(d_act_pad.p + 4, cols, n);
                fmt->act_a8(m, d_x_pad.p + 1, n, cols, act_unaligned, nullptr);
                for (int m_n : {1, 6, 10}) {
                    DevBuf<char> d_ws{fmt->a8_workspace_bytes(m, m_n, true)};
                    fmt->project_a8(m, nullptr, d_y_pad.p + 1, A8OutMode::F32, m_n, nullptr,
                                    d_ws.p, &act_unaligned);
                    ck(cudaDeviceSynchronize());
                    std::vector<float> got(size_t(m_n) * size_t(rows));
                    ck(cudaMemcpy(got.data(), d_y_pad.p + 1, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    std::vector<float> ref_sub(ref.begin(), ref.begin() + ptrdiff_t(got.size()));
                    CHK(max_abs_finite(got, ref_sub) < 1e-2);
                }
            }
        }
    }

    std::fprintf(stderr, "fitq2-hip: all 16 dense codes + no-FMA + short/uneven-K + unaligned + graph OK (dq=%.6f, mv=%.6f)\n",
                 worst_dq, worst_mv);
}

void test_routed_experts_mixed_codes() {
    const WeightFormat * fmt = weight_format(GGML_FITQ2_EXPS);
    CHK(fmt != nullptr && fmt->has_expert_a8() && fmt->has_expert_a8_shared_row_map());

    // All 15 packed codes in one mixed expert bank (plus slot 15 for zero-count coverage in grouped prefill).
    // Exercises every V2RuntimeTileDecoder path + hot fq3p5 + generic fallback + asymmetric paired gate/up codes
    // + flat == dedup + compact variable-offset bank + clamped ReLU^2.
    const int E = 16, rows = 256, cols = 512, topk = 2;
    static constexpr uint8_t kSlotCodes[16] = {
        kFitqCodeFq3p5, kFitqCodeFq3p5, kFitqCodeFq0p5, kFitqCodeFq0p75, kFitqCodeFq1,
        kFitqCodeFq1p25, kFitqCodeFq1p5, kFitqCodeFq1p75, kFitqCodeFq2, kFitqCodeFq2p5,
        kFitqCodeFq3, kFitqCodeFq4, kFitqCodeFq4p5, kFitqCodeFq5, kFitqCodeFq5p5,
        kFitqCodeFq3p5,
    };
    static constexpr uint8_t kUpCodes[16] = {
        kFitqCodeFq3p5, kFitqCodeFq6, kFitqCodeFq0p5, kFitqCodeFq0p75, kFitqCodeFq1,
        kFitqCodeFq1p25, kFitqCodeFq1p5, kFitqCodeFq1p75, kFitqCodeFq2, kFitqCodeFq2p5,
        kFitqCodeFq3, kFitqCodeFq4, kFitqCodeFq4p5, kFitqCodeFq5, kFitqCodeFq5p5,
        kFitqCodeFq3p5,
    };
    std::vector<uint8_t> shared_signs(size_t(cols / 8));
    std::mt19937 s_rng(4242u);
    for (auto & b : shared_signs) b = uint8_t(s_rng() & 255u);

    std::vector<std::vector<char>> raws_g(E), raws_u(E);
    std::vector<uint8_t> layouts_g(E), layouts_u(E);
    size_t max_sb = 0;
    for (int e = 0; e < E; ++e) {
        const bool ro = (e % 2) == 0;
        raws_g[e] = make_v2_payload(kSlotCodes[e], rows, cols, ro, true, 5000u + uint32_t(e), &shared_signs);
        raws_u[e] = make_v2_payload(kUpCodes[e], rows, cols, ro, true, 6000u + uint32_t(e), &shared_signs);
        layouts_g[e] = fitq2_pack_layout(kSlotCodes[e], ro);
        layouts_u[e] = fitq2_pack_layout(kUpCodes[e], ro);
        max_sb = std::max(max_sb, std::max(raws_g[e].size(), raws_u[e].size()));
    }
    const auto bank_g_host = pack_padded_bank(raws_g, max_sb);
    const auto bank_u_host = pack_padded_bank(raws_u, max_sb);
    DevBuf<char> d_bg{bank_g_host.size()}, d_bu{bank_u_host.size()};
    d_bg.put(bank_g_host); d_bu.put(bank_u_host);
    Mat mg{d_bg.p, GGML_FITQ2_EXPS, E * rows, cols, nullptr, fmt, nullptr, uint32_t(max_sb), layouts_g.data()};
    Mat mu{d_bu.p, GGML_FITQ2_EXPS, E * rows, cols, nullptr, fmt, nullptr, uint32_t(max_sb), layouts_u.data()};

    // Build shared A8 input descriptor
    OwnedPool pool;
    const Mat m_in = fmt->load_a8_input(raws_g[0], cols, pool.uploader(), nullptr);

    // 1. Decode (splits=1): flat vs dedup (bit-identical!) across all 15 slots + asymmetric slot 1 (fq3p5 vs fq6),
    //    distinct-token 8-way slot 0 + intermediate width 5 (slot 1) + fused BF16 dedup == flat bitwise parity.
    {
        const int n_tok = 14, total = n_tok * topk;
        const auto x = make_inputs(cols, n_tok, 7100u);
        // Distinct tokens for every slot-0 (8-way: toks 0,2,4,6,8,10,11,12) and slot-1 (5-way: toks 0,1,3,5,7)
        // occurrence so any column swap is caught bitwise; all 15 active slots + sentinel slot -1 covered.
        const std::vector<int> slots = {
            0, 1,  2, 1,  0, 3,  4, 1,  0, 5,  6, 1,  0, 7,
            8, 1,  0, 9, 10,11,  0,12,  0,13,  0,14,  2,-1,
        };
        std::vector<int> slot_of(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) slot_of[size_t(e)] = e;

        DevBuf<float> d_x{x.size()};
        DevBuf<int> d_slots{slots.size()}, d_sof{slot_of.size()}, d_sl_out{slots.size()};
        DevBuf<int> d_dmap{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
        d_x.put(x); d_slots.put(slots); d_sof.put(slot_of);
        tqllm_cuda::moe_dedup_maps(d_slots.p, d_sof.p, total, topk, d_sl_out.p, d_dmap.p, nullptr, total, nullptr);

        DevBuf<char> d_act_buf{fmt->a8_act_bytes(cols, n_tok)};
        A8Act shared = fmt->a8_act_view(d_act_buf.p, cols, n_tok);
        fmt->act_a8(m_in, d_x.p, n_tok, cols, shared, nullptr);

        constexpr float kSentinelF = -13.75f;
        const __nv_bfloat16 kSentinelB = __float2bfloat16_rn(kSentinelF);
        const std::vector<float> init_f(size_t(total) * size_t(rows), kSentinelF);
        const std::vector<__nv_bfloat16> init_b(size_t(total) * size_t(rows), kSentinelB);
        DevBuf<float> d_yg_flat{init_f.size()}, d_yu_flat{init_f.size()};
        DevBuf<float> d_yg_ded{init_f.size()}, d_yu_ded{init_f.size()};
        d_yg_flat.put(init_f); d_yu_flat.put(init_f);
        d_yg_ded.put(init_f);  d_yu_ded.put(init_f);

        A8ExpertRoutes r_flat{};
        r_flat.slots = d_slots.p; r_flat.tokens = n_tok; r_flat.topk = topk;
        A8ExpertRoutes r_ded = r_flat;
        r_ded.dedup = d_dmap.p; r_ded.dedup_groups = total;
        const size_t ex_bytes = fmt->expert_a8_extra_bytes(rows, cols, r_flat, true);
        DevBuf<char> d_ex{ex_bytes};
        if (ex_bytes) ck(cudaMemset(d_ex.p, 0xFF, ex_bytes));
        fmt->expert_gateup_a8(mg, mu, rows, nullptr, r_flat, {d_yg_flat.p}, {d_yu_flat.p}, false, nullptr, nullptr, shared, d_ex.p);
        if (ex_bytes) ck(cudaMemset(d_ex.p, 0xFF, ex_bytes));
        fmt->expert_gateup_a8(mg, mu, rows, nullptr, r_ded,  {d_yg_ded.p},  {d_yu_ded.p},  false, nullptr, nullptr, shared, d_ex.p);
        // Also test non-shared dedup (!shared -> idx_off = 2 + kDedupCols)
        DevBuf<float> d_yg_nosh{init_f.size()}, d_yu_nosh{init_f.size()};
        d_yg_nosh.put(init_f); d_yu_nosh.put(init_f);
        if (ex_bytes) ck(cudaMemset(d_ex.p, 0xFF, ex_bytes));
        fmt->expert_gateup_a8(mg, mu, rows, d_x.p, r_ded, {d_yg_nosh.p}, {d_yu_nosh.p}, false, nullptr, nullptr, {}, d_ex.p);
        // Also verify fused splits==1 flat AND dedup decode with bf16=true match F32 rounded to BF16 bitwise
        DevBuf<__nv_bfloat16> d_yg_bf16{init_b.size()}, d_yu_bf16{init_b.size()};
        DevBuf<__nv_bfloat16> d_yg_dbf16{init_b.size()}, d_yu_dbf16{init_b.size()};
        d_yg_bf16.put(init_b);  d_yu_bf16.put(init_b);
        d_yg_dbf16.put(init_b); d_yu_dbf16.put(init_b);
        fmt->expert_gateup_a8(mg, mu, rows, nullptr, r_flat, {d_yg_bf16.p},  {d_yu_bf16.p},  true, nullptr, nullptr, shared, nullptr);
        fmt->expert_gateup_a8(mg, mu, rows, nullptr, r_ded,  {d_yg_dbf16.p}, {d_yu_dbf16.p}, true, nullptr, nullptr, shared, nullptr);
        ck(cudaDeviceSynchronize());

        const auto yg_f = d_yg_flat.get(init_f.size());
        const auto yu_f = d_yu_flat.get(init_f.size());
        const auto yg_d = d_yg_ded.get(init_f.size());
        const auto yu_d = d_yu_ded.get(init_f.size());
        const auto yg_ns = d_yg_nosh.get(init_f.size());
        const auto yu_ns = d_yu_nosh.get(init_f.size());
        const auto yg_b = d_yg_bf16.get(init_b.size());
        const auto yu_b = d_yu_bf16.get(init_b.size());
        const auto yg_db = d_yg_dbf16.get(init_b.size());
        const auto yu_db = d_yu_dbf16.get(init_b.size());
        CHK(std::memcmp(yg_f.data(), yg_d.data(), yg_f.size() * sizeof(float)) == 0);
        CHK(std::memcmp(yu_f.data(), yu_d.data(), yu_f.size() * sizeof(float)) == 0);
        CHK(std::memcmp(yg_f.data(), yg_ns.data(), yg_f.size() * sizeof(float)) == 0);
        CHK(std::memcmp(yu_f.data(), yu_ns.data(), yu_f.size() * sizeof(float)) == 0);
        CHK(std::memcmp(yg_b.data(), yg_db.data(), yg_b.size() * sizeof(__nv_bfloat16)) == 0);
        CHK(std::memcmp(yu_b.data(), yu_db.data(), yu_b.size() * sizeof(__nv_bfloat16)) == 0);
        for (size_t i = 0; i < yg_f.size(); ++i) {
            CHK(__bfloat162float(yg_b[i]) == __bfloat162float(__float2bfloat16_rn(yg_f[i])));
            CHK(__bfloat162float(yu_b[i]) == __bfloat162float(__float2bfloat16_rn(yu_f[i])));
        }

        for (int a = 0; a < total; ++a) {
            const int sl = slots[size_t(a)];
            if (sl < 0) {
                for (int r = 0; r < rows; ++r) {
                    const size_t idx = size_t(a * rows + r);
                    CHK(std::memcmp(&yg_f[idx], &kSentinelF, 4) == 0);
                    CHK(std::memcmp(&yu_f[idx], &kSentinelF, 4) == 0);
                    CHK(std::memcmp(&yg_b[idx], &kSentinelB, 2) == 0);
                    CHK(std::memcmp(&yu_b[idx], &kSentinelB, 2) == 0);
                }
                continue;
            }
            std::vector<float> ref_g(rows), ref_u(rows);
            const float * xp = x.data() + size_t(a / topk) * size_t(cols);
            fitq2_a8_block128_matvec(raws_g[size_t(sl)], xp, ref_g.data(), rows, cols);
            fitq2_a8_block128_matvec(raws_u[size_t(sl)], xp, ref_u.data(), rows, cols);
            std::vector<float> got_g(yg_f.begin() + ptrdiff_t(a * rows), yg_f.begin() + ptrdiff_t((a + 1) * rows));
            std::vector<float> got_u(yu_f.begin() + ptrdiff_t(a * rows), yu_f.begin() + ptrdiff_t((a + 1) * rows));
            CHK(max_abs_finite(got_g, ref_g) < 5e-3);
            CHK(max_abs_finite(got_u, ref_u) < 5e-3);
        }
    }

    // 2. Grouped prefill across all 15 packed codes: covers >64 multi-tile (70), 33..64 2-pass epilogue (35),
    //    17..32 single-pass multi-group (19), <=16 (1..8, incl. fq1=3), and zero-count (slot 15) + shared_row_map + null host_counts
    {
        const std::vector<int> h_counts = {70, 35, 19, 8, 3, 1, 4, 3, 2, 5, 6, 7, 2, 3, 4, 0};
        const int cap = 70;
        int total_a = 0;
        for (int c : h_counts) total_a += c;
        const int n_tok = (total_a + topk - 1) / topk;
        std::vector<int> h_groups(size_t(E) * size_t(cap), -1);
        std::vector<int> h_row_map(static_cast<size_t>(total_a));
        int cur = 0;
        for (int e = 0; e < E; ++e) {
            for (int j = 0; j < h_counts[size_t(e)]; ++j) {
                h_groups[size_t(e) * size_t(cap) + size_t(j)] = cur;
                h_row_map[size_t(cur)] = cur % n_tok;
                ++cur;
            }
        }
        const auto x = make_inputs(cols, n_tok, 8200u);
        DevBuf<float> d_x{x.size()};
        DevBuf<int> d_cnt{h_counts.size()}, d_grp{h_groups.size()}, d_rmap{h_row_map.size()};
        d_x.put(x); d_cnt.put(h_counts); d_grp.put(h_groups); d_rmap.put(h_row_map);

        DevBuf<char> d_act_buf{fmt->a8_act_bytes(cols, n_tok)};
        A8Act shared = fmt->a8_act_view(d_act_buf.p, cols, n_tok);
        fmt->act_a8(m_in, d_x.p, n_tok, cols, shared, nullptr);

        DevBuf<__nv_bfloat16> d_yg{size_t(total_a) * size_t(rows)}, d_yu{size_t(total_a) * size_t(rows)};
        A8ExpertRoutes r_grp{};
        r_grp.counts = d_cnt.p; r_grp.assignments = d_grp.p; r_grp.tokens = n_tok; r_grp.topk = topk;
        r_grp.slot_count = E; r_grp.list_stride = cap; r_grp.host_counts = h_counts.data(); r_grp.shared_row_map = d_rmap.p;
        DevBuf<char> d_ex{fmt->expert_a8_extra_bytes(rows, cols, r_grp, true)};
        fmt->expert_gateup_a8(mg, mu, rows, nullptr, r_grp, {d_yg.p}, {d_yu.p}, true, nullptr, nullptr, shared, d_ex.p);
        ck(cudaDeviceSynchronize());

        const auto yg = d_yg.get(size_t(total_a) * size_t(rows));
        const auto yu = d_yu.get(size_t(total_a) * size_t(rows));
        // Also verify host_counts == nullptr, runtime-only (meta != nullptr, slot_layouts == nullptr), deliberately
        // wrong host slot_layouts hint, FP32 non-shared bit-exact parity, and grouped HIP graph replay across
        // mutating device counts (mixed -> hot-only -> all-zero) including untouched inactive sentinel rows.
        const __nv_bfloat16 kSent = __float2bfloat16_rn(-7.25f);
        const std::vector<__nv_bfloat16> sent(yg.size(), kSent);
        A8ExpertRoutes r_no_hc = r_grp;
        r_no_hc.host_counts = nullptr;
        const size_t ex2_bytes = fmt->expert_a8_extra_bytes(rows, cols, r_no_hc, true);
        DevBuf<__nv_bfloat16> d_yg2{yg.size()}, d_yu2{yu.size()};
        DevBuf<char> d_ex2{ex2_bytes};
        auto run_bf16 = [&](const Mat & g_mat, const Mat & u_mat, const A8ExpertRoutes & r, void * ex_p, size_t ex_b) {
            d_yg2.put(sent); d_yu2.put(sent);
            ck(cudaMemset(ex_p, 0xFF, ex_b));
            fmt->expert_gateup_a8(g_mat, u_mat, rows, nullptr, r, {d_yg2.p}, {d_yu2.p}, true, nullptr, nullptr, shared, ex_p);
            ck(cudaDeviceSynchronize());
            return std::make_pair(d_yg2.get(yg.size()), d_yu2.get(yu.size()));
        };
        {
            const auto [yg2, yu2] = run_bf16(mg, mu, r_no_hc, d_ex2.p, ex2_bytes);
            CHK(std::memcmp(yg.data(), yg2.data(), yg.size() * 2u) == 0);
            CHK(std::memcmp(yu.data(), yu2.data(), yu.size() * 2u) == 0);
        }
        std::vector<uint64_t> pad_offs(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) pad_offs[size_t(e)] = uint64_t(e) * uint64_t(max_sb);
        DevBuf<uint64_t> d_pad_offs{pad_offs.size()};
        d_pad_offs.put(pad_offs);
        Mat mg_rt = mg, mu_rt = mu;
        mg_rt.meta = d_pad_offs.p; mu_rt.meta = d_pad_offs.p;
        mg_rt.slot_layouts = nullptr; mu_rt.slot_layouts = nullptr;
        {
            const auto [yg_rt, yu_rt] = run_bf16(mg_rt, mu_rt, r_grp, d_ex2.p, ex2_bytes);
            CHK(std::memcmp(yg.data(), yg_rt.data(), yg.size() * 2u) == 0);
            CHK(std::memcmp(yu.data(), yu_rt.data(), yu.size() * 2u) == 0);

            std::vector<uint8_t> bad_lay(E, fitq2_pack_layout(kFitqCodeFq3, true));
            bad_lay[1] = fitq2_pack_layout(kFitqCodeFq2p5, true);
            Mat mg_bad = mg, mu_bad = mu;
            mg_bad.slot_layouts = bad_lay.data(); mu_bad.slot_layouts = bad_lay.data();
            const auto [yg_bad, yu_bad] = run_bf16(mg_bad, mu_bad, r_grp, d_ex2.p, ex2_bytes);
            CHK(std::memcmp(yg.data(), yg_bad.data(), yg.size() * 2u) == 0);
            CHK(std::memcmp(yu.data(), yu_bad.data(), yu.size() * 2u) == 0);
        }
        // FP32 non-shared grouped parity (specialized multi-code vs runtime-only + non-shared all-zero early exit)
        {
            A8ExpertRoutes r_nosh = r_grp;
            r_nosh.shared_row_map = nullptr;
            DevBuf<float> d_fg_s{yg.size()}, d_fu_s{yu.size()}, d_fg_r{yg.size()}, d_fu_r{yu.size()};
            DevBuf<char> d_act_ns{2u * fmt->a8_act_bytes(cols, total_a)};
            fmt->expert_gateup_a8(mg, mu, rows, d_x.p, r_nosh, {d_fg_s.p}, {d_fu_s.p}, false, nullptr, d_act_ns.p, {}, d_ex2.p);
            fmt->expert_gateup_a8(mg_rt, mu_rt, rows, d_x.p, r_nosh, {d_fg_r.p}, {d_fu_r.p}, false, nullptr, d_act_ns.p, {}, d_ex2.p);
            ck(cudaDeviceSynchronize());
            const auto fgs = d_fg_s.get(yg.size()), fus = d_fu_s.get(yu.size());
            const auto fgr = d_fg_r.get(yg.size()), fur = d_fu_r.get(yu.size());
            CHK(std::memcmp(fgs.data(), fgr.data(), fgs.size() * sizeof(float)) == 0);
            CHK(std::memcmp(fus.data(), fur.data(), fus.size() * sizeof(float)) == 0);

            DevBuf<int> d_zcnt{size_t(E)};
            d_zcnt.put(std::vector<int>(E, 0));
            const std::vector<float> fsent(yg.size(), -9.5f);
            d_fg_s.put(fsent); d_fu_s.put(fsent);
            A8ExpertRoutes r_nsz = r_nosh;
            r_nsz.counts = d_zcnt.p; r_nsz.host_counts = nullptr;
            fmt->expert_gateup_a8(mg, mu, rows, d_x.p, r_nsz, {d_fg_s.p}, {d_fu_s.p}, false, nullptr, d_act_ns.p, {}, d_ex2.p);
            ck(cudaDeviceSynchronize());
            CHK(d_fg_s.get(yg.size()) == fsent && d_fu_s.get(yu.size()) == fsent);
        }
        // Grouped HIP graph capture (host_counts == nullptr) replayed across mixed -> hot-only -> all-zero device counts
        {
            DevBuf<int> d_dyn_cnt{size_t(E)};
            A8ExpertRoutes r_gr = r_no_hc;
            r_gr.counts = d_dyn_cnt.p;
            cudaStream_t cap_s = nullptr;
            ck(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gx = nullptr;
            ck(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
            fmt->expert_gateup_a8(mg, mu, rows, nullptr, r_gr, {d_yg2.p}, {d_yu2.p}, true, cap_s, nullptr, shared, d_ex2.p);
            ck(cudaStreamEndCapture(cap_s, &gr));
            CHK(gr != nullptr);
            ck(cudaGraphInstantiate(&gx, gr, 0));
            std::vector<int> hot_cnt(E, 0);
            hot_cnt[0] = 7; hot_cnt[8] = 2; hot_cnt[9] = 5; hot_cnt[10] = 4; hot_cnt[11] = 3;
            const std::vector<int> zero_cnt(E, 0);
            for (const std::vector<int> & cur_cnt : {h_counts, hot_cnt, zero_cnt}) {
                d_dyn_cnt.put(cur_cnt);
                d_yg2.put(sent); d_yu2.put(sent);
                ck(cudaGraphLaunch(gx, cap_s));
                ck(cudaStreamSynchronize(cap_s));
                const auto gy = d_yg2.get(yg.size()), uy = d_yu2.get(yu.size());
                for (int e = 0; e < E; ++e) {
                    for (int j = 0; j < h_counts[size_t(e)]; ++j) {
                        const int a = h_groups[size_t(e) * size_t(cap) + size_t(j)];
                        const __nv_bfloat16 * eg = (j < cur_cnt[size_t(e)]) ? &yg[size_t(a * rows)] : sent.data();
                        const __nv_bfloat16 * eu = (j < cur_cnt[size_t(e)]) ? &yu[size_t(a * rows)] : sent.data();
                        CHK(std::memcmp(&gy[size_t(a * rows)], eg, size_t(rows) * 2u) == 0);
                        CHK(std::memcmp(&uy[size_t(a * rows)], eu, size_t(rows) * 2u) == 0);
                    }
                }
            }
            ck(cudaGraphExecDestroy(gx));
            ck(cudaGraphDestroy(gr));
            ck(cudaStreamDestroy(cap_s));
        }
        for (int e = 0; e < E; ++e) {
            for (int j = 0; j < h_counts[size_t(e)]; ++j) {
                const int a = h_groups[size_t(e) * size_t(cap) + size_t(j)];
                const float * xp = x.data() + size_t(h_row_map[size_t(a)]) * size_t(cols);
                std::vector<float> ref_g(rows), ref_u(rows);
                fitq2_a8_block128_matvec(raws_g[size_t(e)], xp, ref_g.data(), rows, cols);
                fitq2_a8_block128_matvec(raws_u[size_t(e)], xp, ref_u.data(), rows, cols);
                for (int r = 0; r < rows; ++r) {
                    const float gg = __bfloat162float(yg[size_t(a * rows + r)]);
                    const float gu = __bfloat162float(yu[size_t(a * rows + r)]);
                    const float rg = __bfloat162float(__float2bfloat16_rn(ref_g[size_t(r)]));
                    const float ru = __bfloat162float(__float2bfloat16_rn(ref_u[size_t(r)]));
                    CHK(std::isfinite(gg) && std::fabs(gg - rg) <= std::max(1e-3f, std::fabs(rg) * 1.6e-2f));
                    CHK(std::isfinite(gu) && std::fabs(gu - ru) <= std::max(1e-3f, std::fabs(ru) * 1.6e-2f));
                }
            }
        }

        // 3. expert_down_a8_bf16_clamped_relu_sqr on grouped routes (per_assignment = true!)
        const auto xd = make_inputs(cols, total_a, 9300u);
        std::vector<__nv_bfloat16> xd_bf(xd.size());
        std::vector<float> xd_act(xd.size());
        const float clamp = 16.0f;
        for (size_t i = 0; i < xd.size(); ++i) {
            xd_bf[i] = __float2bfloat16_rn(xd[i]);
            const float bx = __bfloat162float(xd_bf[i]);
            float y = 0.0f;
            if (bx > 0.0f) { const float c = clamp * std::tanh(bx / clamp); y = __half2float(__float2half(c * c)); }
            xd_act[i] = y;
        }
        DevBuf<__nv_bfloat16> d_xd{xd_bf.size()};
        d_xd.put(xd_bf);
        DevBuf<float> d_yd{size_t(total_a) * size_t(rows)};
        A8ExpertRoutes r_dn{};
        r_dn.counts = d_cnt.p; r_dn.assignments = d_grp.p; r_dn.tokens = n_tok; r_dn.topk = topk;
        r_dn.slot_count = E; r_dn.list_stride = cap; r_dn.host_counts = h_counts.data();
        DevBuf<char> d_ws_dn{fmt->a8_act_bytes(cols, total_a)};
        DevBuf<char> d_ex_dn{fmt->expert_a8_extra_bytes(rows, cols, r_dn, false)};
        CHK(fmt->expert_down_a8_bf16_clamped_relu_sqr(mg, rows, d_xd.p, clamp, r_dn, {d_yd.p}, false, nullptr, d_ws_dn.p, d_ex_dn.p));
        ck(cudaDeviceSynchronize());
        const auto yd = d_yd.get(size_t(total_a) * size_t(rows));
        for (int e = 0; e < E; ++e) {
            for (int j = 0; j < h_counts[size_t(e)]; ++j) {
                const int a = h_groups[size_t(e) * size_t(cap) + size_t(j)];
                std::vector<float> ref_d(rows);
                fitq2_a8_block128_matvec(raws_g[size_t(e)], xd_act.data() + size_t(a) * size_t(cols), ref_d.data(), rows, cols);
                std::vector<float> got_d(yd.begin() + ptrdiff_t(a * rows), yd.begin() + ptrdiff_t((a + 1) * rows));
                CHK(max_abs_finite(got_d, ref_d) < 5e-2);
            }
        }
        // 4. Compact variable-offset bank (bank.meta != nullptr, allow_smaller=true) + expert_down_a8 (F16 input)
        std::vector<uint64_t> offsets(static_cast<size_t>(E));
        size_t compact_total = 0;
        for (int e = 0; e < E; ++e) {
            offsets[size_t(e)] = compact_total;
            compact_total += raws_g[size_t(e)].size();
        }
        std::vector<char> compact_bank(compact_total, 0);
        for (int e = 0; e < E; ++e) {
            std::memcpy(compact_bank.data() + offsets[size_t(e)], raws_g[size_t(e)].data(), raws_g[size_t(e)].size());
        }
        DevBuf<char> d_cbank{compact_bank.size()};
        DevBuf<uint64_t> d_offs{offsets.size()};
        d_cbank.put(compact_bank);
        d_offs.put(offsets);
        Mat mc{d_cbank.p, GGML_FITQ2_EXPS, E * rows, cols, nullptr, fmt, d_offs.p, uint32_t(max_sb), layouts_g.data()};
        std::vector<__half> xdh(xd.size());
        std::vector<float> xdhq(xd.size());
        for (size_t i = 0; i < xd.size(); ++i) { xdh[i] = __float2half_rn(xd[i]); xdhq[i] = __half2float(xdh[i]); }
        DevBuf<__half> d_xdh{xdh.size()};
        d_xdh.put(xdh);
        fmt->expert_down_a8(mc, rows, d_xdh.p, r_dn, {d_yd.p}, false, nullptr, d_ws_dn.p, d_ex_dn.p);
        ck(cudaDeviceSynchronize());
        const auto ydc = d_yd.get(size_t(total_a) * size_t(rows));
        for (int e = 0; e < E; ++e) {
            for (int j = 0; j < h_counts[size_t(e)]; ++j) {
                const int a = h_groups[size_t(e) * size_t(cap) + size_t(j)];
                std::vector<float> ref_d(rows);
                fitq2_a8_block128_matvec(raws_g[size_t(e)], xdhq.data() + size_t(a) * size_t(cols), ref_d.data(), rows, cols);
                std::vector<float> got_d(ydc.begin() + ptrdiff_t(a * rows), ydc.begin() + ptrdiff_t((a + 1) * rows));
                CHK(max_abs_finite(got_d, ref_d) < 5e-3);
            }
        }
    }
    std::fprintf(stderr, "fitq2-hip: mixed-code routed experts (flat == dedup, grouped prefill, compact bank, clamped ReLU^2) OK\n");
}

void test_async_alloc_interleave_and_capture() {
    // Regression test for ROCm 7.1 gfx1201 mempool VA reuse fault when hipMalloc/hipFree interleaves with
    // cudaMallocAsync/cudaFreeAsync (Scratch in dequant_h / project_a8 without external workspace).
    const WeightFormat * fmt = weight_format(GGML_FITQ2_FQ5);
    CHK(fmt != nullptr);
    const int rows = 256, cols = 512;
    const auto raw = make_v2_payload(kFitqCodeFq5, rows, cols, /*rot_out=*/true, false, 12345u);
    for (int iter = 0; iter < 25; ++iter) {
        OwnedPool pool;
        const Mat m = fmt->load(raw, rows, cols, pool.uploader(), nullptr);
        DevBuf<__half> d_dq{size_t(rows) * size_t(cols)};
        fmt->dequant_h(m, d_dq.p, nullptr);
        ck(cudaDeviceSynchronize());
    }

    cudaStream_t s = nullptr, sib = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    ck(cudaStreamCreateWithFlags(&sib, cudaStreamNonBlocking));
    void * pre = nullptr;
    ck(cudaMalloc(&pre, 256));

    // 1. Active stream capture invalidation + sticky error on cudaMallocAsync (explicit stream + invalidated follow-up)
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    ck(cudaMemsetAsync(pre, 1, 64, s));
    void * p = reinterpret_cast<void *>(0x1);
    CHK(cudaMallocAsync(&p, 1024, s) == cudaErrorStreamCaptureUnsupported && p == nullptr);
    CHK(cudaGetLastError() == cudaErrorStreamCaptureUnsupported);
    p = reinterpret_cast<void *>(0x1);
    CHK(cudaMallocAsync(&p, 1024, s) == cudaErrorStreamCaptureInvalidated && p == nullptr);
    CHK(cudaGetLastError() == cudaErrorStreamCaptureInvalidated);
    cudaGraph_t gr = reinterpret_cast<cudaGraph_t>(0x1);
    CHK(cudaStreamEndCapture(s, &gr) == cudaErrorStreamCaptureInvalidated && gr == nullptr);
    CHK(cudaGetLastError() == cudaErrorStreamCaptureInvalidated);
    ck(cudaMemsetAsync(pre, 2, 64, s));
    ck(cudaStreamSynchronize(s));

    // 2. Active stream capture invalidation + sticky error on cudaFreeAsync (separate capture, pointer stays valid)
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    ck(cudaMemsetAsync(pre, 3, 64, s));
    CHK(cudaFreeAsync(pre, s) == cudaErrorStreamCaptureUnsupported);
    CHK(cudaGetLastError() == cudaErrorStreamCaptureUnsupported);
    CHK(cudaFreeAsync(pre, s) == cudaErrorStreamCaptureInvalidated);
    CHK(cudaGetLastError() == cudaErrorStreamCaptureInvalidated);
    gr = reinterpret_cast<cudaGraph_t>(0x1);
    CHK(cudaStreamEndCapture(s, &gr) == cudaErrorStreamCaptureInvalidated && gr == nullptr);
    CHK(cudaGetLastError() == cudaErrorStreamCaptureInvalidated);
    ck(cudaMemsetAsync(pre, 4, 64, s));
    ck(cudaStreamSynchronize(s));

    // 3. PTDS null-stream capture invalidation + ROCm 7.1.1 status-reset regression (stream must return to None!)
    ck(cudaStreamBeginCapture(nullptr, cudaStreamCaptureModeThreadLocal));
    ck(cudaMemsetAsync(pre, 5, 64, nullptr));
    p = reinterpret_cast<void *>(0x1);
    CHK(cudaMallocAsync(&p, 1024, nullptr) == cudaErrorStreamCaptureUnsupported && p == nullptr);
    CHK(cudaGetLastError() == cudaErrorStreamCaptureUnsupported);
    gr = reinterpret_cast<cudaGraph_t>(0x1);
    CHK(cudaStreamEndCapture(nullptr, &gr) == cudaErrorStreamCaptureInvalidated && gr == nullptr);
    CHK(cudaGetLastError() == cudaErrorStreamCaptureInvalidated);
    cudaStreamCaptureStatus st_after = cudaStreamCaptureStatusActive;
    CHK(cudaStreamIsCapturing(nullptr, &st_after) == cudaSuccess && st_after == cudaStreamCaptureStatusNone);
    ck(cudaMemsetAsync(pre, 6, 64, nullptr));
    ck(cudaStreamSynchronize(nullptr));

    // 4. Sibling-capture preservation: active ThreadLocal capture on `s` survives cudaMallocAsync/cudaFreeAsync on `sib`
    //    and explicit cudaStreamLegacy must succeed without crashing.
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    void * q = nullptr;
    CHK(cudaMallocAsync(&q, 512, sib) == cudaSuccess && q != nullptr);
    CHK(cudaFreeAsync(q, sib) == cudaSuccess);
    void * leg = nullptr;
    CHK(cudaMallocAsync(&leg, 512, cudaStreamLegacy) == cudaSuccess && leg != nullptr);
    CHK(cudaFreeAsync(leg, cudaStreamLegacy) == cudaSuccess);
    gr = nullptr;
    CHK(cudaStreamEndCapture(s, &gr) == cudaSuccess && gr != nullptr);
    ck(cudaGraphDestroy(gr));

    ck(cudaFree(pre));
    ck(cudaStreamDestroy(sib));
    ck(cudaStreamDestroy(s));
    std::fprintf(stderr, "fitq2-hip: async alloc interleave (25 iters) + capture invalidation + sibling preservation OK\n");
}

void test_splits_and_half_interfaces() {
    // Exercise uneven splits=2 (cols=1408, nb=11) & splits=4 (cols=4096) across hot + low-bit specialized
    // routed-expert codes (fq3p5, fq1p75, fq1p5, fq1p25, fq1, fq0p75): flat == dedup with poisoned extra_ws
    // and sentinel-poisoned outputs (slot == -1 untouched), expert_matvec, expert_gemm, and dense F16 matvec.
    const WeightFormat * efmt = weight_format(GGML_FITQ2_EXPS);
    const WeightFormat * dfmt = weight_format(GGML_FITQ2_FQ3P5);
    CHK(efmt != nullptr && dfmt != nullptr);

    OwnedPool pool;
    static constexpr uint8_t kSplitCodes[6] = {
        kFitqCodeFq3p5, kFitqCodeFq1p75, kFitqCodeFq1p5, kFitqCodeFq1p25, kFitqCodeFq1, kFitqCodeFq0p75,
    };
    const __nv_bfloat16 kSentinel = __float2bfloat16_rn(-13.75f);
    for (int cols : {1408, 4096}) {
        const int E = 6, rows = 256, topk = 2, n_tok = 7, total = n_tok * topk;
        const int expect_splits = (cols == 4096) ? 4 : 2;
        CHK(v2_decode_splits(rows, cols, total, 1) == expect_splits);
        std::vector<uint8_t> signs(size_t(cols / 8), 0x5Au);
        std::vector<std::vector<char>> raws(E);
        size_t sb = 0;
        for (int e = 0; e < E; ++e) {
            raws[e] = make_v2_payload(kSplitCodes[e], rows, cols, (e % 2) == 0, true, 15000u + uint32_t(cols + e), &signs);
            sb = std::max(sb, raws[e].size());
        }
        const auto bank = pack_padded_bank(raws, sb);
        DevBuf<char> d_bank{bank.size()};
        d_bank.put(bank);
        Mat mb{d_bank.p, GGML_FITQ2_EXPS, E * rows, cols, nullptr, efmt, nullptr, uint32_t(sb)};

        const auto xf = make_inputs(cols, n_tok, 16000u + uint32_t(cols));
        std::vector<__half> xh(xf.size());
        std::vector<float> xhq(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) { xh[i] = __float2half_rn(xf[i]); xhq[i] = __half2float(xh[i]); }
        // Exercise cols >= 2 dedup across all 5 low-bit codes (incl. a 3-col group on slot 4 / fq1) + negative sentinel.
        const std::vector<int> slots = {0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 4, 0, -1};
        const std::vector<int> sof = {0, 1, 2, 3, 4, 5};
        DevBuf<__half> d_xh{xh.size()};
        DevBuf<int> d_sl{slots.size()}, d_sof{sof.size()}, d_slo{slots.size()};
        DevBuf<int> d_dmap{size_t(total) * size_t(tqllm_cuda::kDedupStride)};
        d_xh.put(xh); d_sl.put(slots); d_sof.put(sof);
        tqllm_cuda::moe_dedup_maps(d_sl.p, d_sof.p, total, topk, d_slo.p, d_dmap.p, nullptr, total, nullptr);

        const std::vector<__nv_bfloat16> init_y(size_t(total) * size_t(rows), kSentinel);
        DevBuf<__nv_bfloat16> d_y_flat{init_y.size()}, d_y_ded{init_y.size()}, d_y_mv{init_y.size()};
        d_y_flat.put(init_y); d_y_ded.put(init_y); d_y_mv.put(init_y);
        DevBuf<float> d_xf{xf.size()};
        d_xf.put(xf);
        const Mat m_in = efmt->load_a8_input(raws[0], cols, pool.uploader(), nullptr);
        DevBuf<char> d_act_buf{efmt->a8_act_bytes(cols, n_tok)};
        A8Act shared = efmt->a8_act_view(d_act_buf.p, cols, n_tok);
        efmt->act_a8(m_in, d_xf.p, n_tok, cols, shared, nullptr);

        A8ExpertRoutes rf{}; rf.slots = d_sl.p; rf.tokens = n_tok; rf.topk = topk;
        A8ExpertRoutes rd = rf; rd.dedup = d_dmap.p; rd.dedup_groups = total;
        const size_t ex_bytes = efmt->expert_a8_extra_bytes(rows, cols, rf, false);
        DevBuf<char> d_ex{ex_bytes};
        ck(cudaMemset(d_ex.p, 0xFF, ex_bytes));
        efmt->expert_gateup_a8(mb, {}, rows, nullptr, rf, {d_y_flat.p}, {}, true, nullptr, nullptr, shared, d_ex.p);
        // Poison extra_ws between calls so dedup cannot pass by reading stale flat accumulators.
        ck(cudaMemset(d_ex.p, 0xFF, ex_bytes));
        efmt->expert_gateup_a8(mb, {}, rows, nullptr, rd, {d_y_ded.p},  {}, true, nullptr, nullptr, shared, d_ex.p);
        efmt->expert_matvec(mb, d_xh.p, d_y_mv.p, rows, d_sl.p, n_tok, topk, false, nullptr);
        ck(cudaDeviceSynchronize());

        const auto yf = d_y_flat.get(init_y.size());
        const auto yd = d_y_ded.get(init_y.size());
        const auto ymv = d_y_mv.get(init_y.size());
        CHK(std::memcmp(yf.data(), yd.data(), yf.size() * 2) == 0);
        for (int a = 0; a < total; ++a) {
            const int sl = slots[size_t(a)];
            if (sl < 0) {
                for (int r = 0; r < rows; ++r) {
                    const size_t idx = size_t(a * rows + r);
                    CHK(std::memcmp(&yf[idx], &kSentinel, 2) == 0);
                    CHK(std::memcmp(&yd[idx], &kSentinel, 2) == 0);
                    CHK(std::memcmp(&ymv[idx], &kSentinel, 2) == 0);
                }
                continue;
            }
            std::vector<float> ref_f(rows), ref_h(rows);
            fitq2_a8_block128_matvec(raws[size_t(sl)], xf.data() + size_t(a / topk) * size_t(cols), ref_f.data(), rows, cols);
            fitq2_a8_block128_matvec(raws[size_t(sl)], xhq.data() + size_t(a / topk) * size_t(cols), ref_h.data(), rows, cols);
            for (int r = 0; r < rows; ++r) {
                const float gd = __bfloat162float(yd[size_t(a * rows + r)]);
                const float rfd = __bfloat162float(__float2bfloat16_rn(ref_f[size_t(r)]));
                CHK(std::isfinite(gd) && std::fabs(gd - rfd) <= std::max(1e-2f, std::fabs(rfd) * 2e-2f));
                const float g = __bfloat162float(ymv[size_t(a * rows + r)]);
                const float rfv = __bfloat162float(__float2bfloat16_rn(ref_h[size_t(r)]));
                CHK(std::isfinite(g) && std::fabs(g - rfv) <= std::max(1e-2f, std::fabs(rfv) * 2e-2f));
            }
        }

        // Exercise WeightFormat::expert_gemm (both per_assignment=false and per_assignment=true with topk > 1)
        if (cols == 1408) {
            const std::vector<int> h_cnt = {2, 2, 2, 2, 3, 2};
            const int cap = 3;
            const std::vector<int> h_asg = {0, 12, -1, 1, 6, -1, 2, 7, -1, 3, 8, -1, 4, 9, 11, 5, 10, -1};
            DevBuf<int> d_cnt{h_cnt.size()}, d_asg{h_asg.size()};
            d_cnt.put(h_cnt); d_asg.put(h_asg);
            for (bool per_assign : {false, true}) {
                const auto xgf = make_inputs(cols, per_assign ? total : n_tok, per_assign ? 19100u : 19200u);
                std::vector<__half> xgh(xgf.size());
                std::vector<float> xghq(xgf.size());
                for (size_t i = 0; i < xgf.size(); ++i) { xgh[i] = __float2half_rn(xgf[i]); xghq[i] = __half2float(xgh[i]); }
                DevBuf<__half> d_xgh{xgh.size()};
                d_xgh.put(xgh);
                DevBuf<__nv_bfloat16> d_yg{size_t(total) * size_t(rows)};
                d_yg.put(init_y);
                CHK(efmt->expert_gemm(mb, d_xgh.p, d_yg.p, rows, d_cnt.p, d_asg.p, cap, E, topk, per_assign, nullptr));
                ck(cudaDeviceSynchronize());
                const auto yg = d_yg.get(size_t(total) * size_t(rows));
                for (int e = 0; e < E; ++e) {
                    for (int j = 0; j < h_cnt[size_t(e)]; ++j) {
                        const int a = h_asg[size_t(e * cap + j)];
                        const int xrow = per_assign ? a : (a / topk);
                        std::vector<float> ref(rows);
                        fitq2_a8_block128_matvec(raws[size_t(e)], xghq.data() + size_t(xrow) * size_t(cols), ref.data(), rows, cols);
                        for (int r = 0; r < rows; ++r) {
                            const float g = __bfloat162float(yg[size_t(a * rows + r)]);
                            const float rfv = __bfloat162float(__float2bfloat16_rn(ref[size_t(r)]));
                            CHK(std::isfinite(g) && std::fabs(g - rfv) <= std::max(1e-2f, std::fabs(rfv) * 2e-2f));
                        }
                    }
                }
                for (int a = 0; a < total; ++a) {
                    if (slots[size_t(a)] < 0) {
                        CHK(std::memcmp(&yg[size_t(a * rows)], init_y.data(), size_t(rows) * sizeof(kSentinel)) == 0);
                    }
                }
            }
        }
    }

    // Dense F16 matvec / matvec_f32
    const auto draw = make_v2_payload(kFitqCodeFq3p5, 128, 512, false, false, 17000u);
    const Mat dm = dfmt->load(draw, 128, 512, pool.uploader(), nullptr);
    const auto dxf = make_inputs(512, 3, 18000u);
    std::vector<__half> dxh(dxf.size());
    std::vector<float> dxhq(dxf.size());
    for (size_t i = 0; i < dxf.size(); ++i) { dxh[i] = __float2half_rn(dxf[i]); dxhq[i] = __half2float(dxh[i]); }
    DevBuf<__half> dd_xh{dxh.size()};
    dd_xh.put(dxh);
    DevBuf<float> dd_yf{3u * 128u};
    DevBuf<__nv_bfloat16> dd_yb{3u * 128u};
    dfmt->matvec_f32(dm, dd_xh.p, dd_yf.p, 3, nullptr);
    dfmt->matvec(dm, dd_xh.p, dd_yb.p, 3, nullptr);
    ck(cudaDeviceSynchronize());
    const auto dyf = dd_yf.get(3u * 128u);
    const auto dyb = dd_yb.get(3u * 128u);
    for (int t = 0; t < 3; ++t) {
        std::vector<float> ref(128);
        fitq2_a8_block128_matvec(draw, dxhq.data() + size_t(t) * 512u, ref.data(), 128, 512);
        std::vector<float> got(dyf.begin() + ptrdiff_t(t * 128), dyf.begin() + ptrdiff_t((t + 1) * 128));
        CHK(max_abs_finite(got, ref) < 5e-3);
        for (int r = 0; r < 128; ++r) {
            CHK(__bfloat162float(dyb[size_t(t * 128 + r)]) == __bfloat162float(__float2bfloat16_rn(got[size_t(r)])));
        }
    }
    std::fprintf(stderr, "fitq2-hip: splits=2/4 poisoned dedup + expert_matvec + expert_gemm + dense matvec OK\n");
}

void test_fitq2_nemochonk_e2e() {
    using namespace nemochonk_test;
    struct TempDir {
        std::filesystem::path p;
        explicit TempDir(std::filesystem::path path) : p(std::move(path)) {
            std::filesystem::remove_all(p);
            std::filesystem::create_directories(p);
        }
        ~TempDir() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    };
    const TempDir dir(std::filesystem::temp_directory_path() /
                      ("tqllm_test_fitq2_hip_" + std::to_string(tqllm::os::process_id())));

    constexpr int latent = 128, ff_exp = 256, ctx = 64;
    // Build a valid base BF16 GGUF via mini_nemochonk, open it, then overlay virtual FITQ 2.0 dense + mixed-code expert tensors
    // (FITQ 2.0 checkpoints are loaded as virtual GgufFile tensors, not physical GGUF files).
    auto add_dummy_exps = [](GgufWriter & g, nemochonk_test::Rng & rng, const std::string & pl) {
        g.add_tensor(pl + "ffn_up_exps.weight", GGML_BF16, {latent, ff_exp, MiniDims::n_exp},
                     to_bf16_bytes(rng.vec(size_t(MiniDims::n_exp) * ff_exp * latent, 0.05f)));
        g.add_tensor(pl + "ffn_down_exps.weight", GGML_BF16, {ff_exp, latent, MiniDims::n_exp},
                     to_bf16_bytes(rng.vec(size_t(MiniDims::n_exp) * latent * ff_exp, 0.05f)));
    };
    GgufWriter gw = mini_nemochonk(latent, ff_exp, ctx, add_dummy_exps);
    const auto gguf_path = dir.p / "mini_base.gguf";
    gw.write(gguf_path.string());

    GgufFile g = gguf_open(gguf_path.string());
    // Replace dense FFN (blk.0) with FITQ2 FQ5 and routed experts (blk.2) with mixed-code GGML_FITQ2_EXPS (fq3p5/fq3/fq4).
    auto set_v2_dense = [&](const std::string & name, uint8_t code, int rows, int cols, bool rot_out, uint32_t seed) {
        auto raw = std::make_shared<std::vector<char>>(make_v2_payload(code, rows, cols, rot_out, false, seed));
        GgufTensor t;
        t.type = fitq2_dense_gguf_type(code);
        t.ne = {uint64_t(cols), uint64_t(rows)};
        t.bytes = raw->size();
        t.make = [raw] { return *raw; };
        g.tensors[name] = std::move(t);
    };
    set_v2_dense("blk.0.ffn_up.weight",   kFitqCodeFq5, MiniDims::ff_dense, MiniDims::D, true, 19001u);
    set_v2_dense("blk.0.ffn_down.weight", kFitqCodeFq5, MiniDims::D, MiniDims::ff_dense, true, 19002u);

    const std::string pl = "blk." + std::to_string(MiniDims::moe_block) + ".";
    const int n_exp = MiniDims::n_exp;
    std::vector<uint8_t> shared_s(static_cast<size_t>(latent / 8), 0xA5u);
    auto set_v2_exps = [&](const std::string & name, int rows, int cols, const std::vector<uint8_t> * sh_s, uint32_t base_seed) {
        auto slots = std::make_shared<std::vector<std::vector<char>>>(static_cast<size_t>(n_exp));
        size_t max_sb = 0;
        static constexpr uint8_t kC[3] = {kFitqCodeFq3p5, kFitqCodeFq3, kFitqCodeFq4};
        for (int e = 0; e < n_exp; ++e) {
            (*slots)[size_t(e)] = make_v2_payload(kC[e % 3], rows, cols, true, true, base_seed + uint32_t(e), sh_s);
            max_sb = std::max(max_sb, (*slots)[size_t(e)].size());
        }
        for (int e = 0; e < n_exp; ++e) {
            auto & s = (*slots)[size_t(e)];
            s.resize(max_sb, 0);
            FitqMat h{};
            std::memcpy(&h, s.data(), sizeof h);
            h.slot_bytes = uint32_t(max_sb);
            std::memcpy(s.data(), &h, sizeof h);
        }
        GgufTensor t;
        t.type = GGML_FITQ2_EXPS;
        t.ne = {uint64_t(cols), uint64_t(rows), uint64_t(n_exp)};
        t.bytes = uint64_t(max_sb) * uint64_t(n_exp);
        t.uniform_slices = true;
        t.make_slice = [slots](uint64_t e) { CHK(e < slots->size()); return (*slots)[size_t(e)]; };
        t.read_slice_body = [slots, max_sb](uint64_t e, char * dst, size_t dst_b, bool) {
            CHK(e < slots->size() && dst_b == max_sb);
            std::memcpy(dst, (*slots)[size_t(e)].data(), max_sb);
        };
        g.tensors[name] = std::move(t);
    };
    set_v2_exps(pl + "ffn_up_exps.weight",   ff_exp, latent, &shared_s, 20000u);
    set_v2_exps(pl + "ffn_down_exps.weight", latent, ff_exp, nullptr,   21000u);
    {
        FitqSlot hdr{};
        hdr.cols = uint32_t(latent);
        hdr.rot_in_log2 = 7;
        hdr.flags = kFitqV2Flags | kFitqFlagInSign;
        hdr.sign_bytes = uint32_t(shared_s.size());
        GgufValue & dv = g.kv["tqllm.a8." + pl + "gate_input"];
        dv.num = 7.0;
        dv.str.resize(sizeof hdr + shared_s.size());
        std::memcpy(dv.str.data(), &hdr, sizeof hdr);
        std::memcpy(dv.str.data() + sizeof hdr, shared_s.data(), shared_s.size());
    }

    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);

    const std::vector<int32_t> ids = {3, 17, 5, 42, 9, 31, 12, 4, 22, 8, 19, 11, 7, 25, 51, 39, 14, 28, 6, 33};
    const std::vector<uint32_t> u_ids(ids.begin(), ids.end());
    NemoChonkCpuRef cpu_ref(g, cfg);
    const auto ref_logits = cpu_ref.forward_sequence(ids);
    const int V = cfg.vocab;
    std::vector<uint32_t> ref_greedy(ids.size());
    for (size_t t = 0; t < ids.size(); ++t) {
        const auto r0 = ref_logits.begin() + ptrdiff_t(t * size_t(V));
        ref_greedy[t] = uint32_t(std::max_element(r0, r0 + V) - r0);
    }

    auto eng = make_nemochonk_engine(g, cfg, uint32_t(ctx), {0, uint32_t(cfg.n_layer)}, {},
                                     size_t(16) << 20, size_t(64) << 20);
    // 1. Batched prefill (n = 20 > 16 -> exercises grouped FITQ2 expert prefill)
    eng->spec_begin(u_ids, 1u, 0);
    const auto spec_out = eng->spec_finish(nullptr);
    CHK(spec_out.size() == 1u && spec_out[0] == ref_greedy.back());

    // 2. Incremental decode across 20 tokens exercising HIP graph capture + replay
    for (size_t t = 0; t < u_ids.size(); ++t) {
        CHK(eng->step(u_ids[t], uint32_t(t), true, nullptr) == ref_greedy[t]);
    }
    const auto gs = nemochonk_decode_graph_stats(*eng);
    CHK(gs.captures >= 1u && gs.replays > 0u);

    // 3. 4-token verify + commit + continuation
    for (size_t t = 0; t < 6; ++t) (void) eng->step(u_ids[t], uint32_t(t), false, nullptr);
    uint32_t v_next[4] = {};
    eng->verify(u_ids.data() + 6, 4, 6u, v_next);
    for (int i = 0; i < 4; ++i) CHK(v_next[i] == ref_greedy[size_t(6 + i)]);
    eng->commit(2);
    CHK(eng->step(u_ids[8], 8u, true, nullptr) == ref_greedy[8]);
    CHK(eng->step(u_ids[9], 9u, true, nullptr) == ref_greedy[9]);

    std::fprintf(stderr, "fitq2-hip: end-to-end NemoChonk FITQ2 parity OK (graph captures=%llu replays=%llu)\n",
                 static_cast<unsigned long long>(gs.captures), static_cast<unsigned long long>(gs.replays));
}

void test_grouped_slices_a8() {
    uint32_t seed = 31000u;
    auto run_grouped_case = [&](uint8_t code, int groups, int rows, int cols, bool rot_out, bool mixed_rot_in,
                                const std::vector<int> & ns, bool test_all_modes, bool test_graph, int graph_n = 6) {
        const WeightFormat * fmt = weight_format(fitq2_dense_gguf_type(code));
        CHK(fmt != nullptr);
        OwnedPool pool;
        std::vector<Mat> slices;
        slices.reserve(size_t(groups));
        for (int g = 0; g < groups; ++g) {
            const bool rot_in = mixed_rot_in ? ((g & 1) == 0) : true;
            auto raw = make_v2_payload(code, rows, cols, rot_out, false, seed++, nullptr, rot_in);
            slices.push_back(fmt->load(raw, rows, cols, pool.uploader(), nullptr));
        }
        CHK(fmt->grouped_slices_a8_supported(slices.data(), groups));
        size_t prev_ws = 0;
        for (int n = 1; n <= 10; ++n) {
            const size_t ws = fmt->grouped_slices_a8_workspace_bytes(slices.data(), groups, n);
            CHK(ws > 0 && ws >= prev_ws);
            prev_ws = ws;
        }

        for (int n : ns) {
            const auto x = make_inputs(groups * cols, n, seed++);
            DevBuf<float> dx{x.size()};
            dx.put(x);
            const size_t exact_ws = fmt->grouped_slices_a8_workspace_bytes(slices.data(), groups, n);
            DevBuf<char> dws{exact_ws + 2u};
            ck(cudaMemset(dws.p, 0xA5, exact_ws + 2u));

            const std::vector<A8OutMode> modes = test_all_modes
                ? std::vector<A8OutMode>{A8OutMode::F32, A8OutMode::BF16, A8OutMode::BF16AsF32, A8OutMode::F16FromBf16}
                : std::vector<A8OutMode>{A8OutMode::F32};
            for (A8OutMode mode : modes) {
                const size_t elem_b = a8_out_elem_bytes(mode);
                const size_t out_b = size_t(n) * size_t(groups) * size_t(rows) * elem_b;
                const size_t guard_b = 16u;
                const size_t off = test_all_modes ? (guard_b + elem_b) : guard_b;
                DevBuf<char> dy_grp{off + out_b + guard_b};
                ck(cudaMemset(dy_grp.p, 0x5A, off + out_b + guard_b));
                CHK(fmt->grouped_slices_project_a8(slices.data(), groups, dx.p, dy_grp.p + off, mode, n, nullptr,
                                                   dws.p + 1));
                ck(cudaDeviceSynchronize());
                const auto ws_tail = dws.get(exact_ws + 2u);
                CHK(uint8_t(ws_tail[0]) == 0xA5u && uint8_t(ws_tail[exact_ws + 1u]) == 0xA5u);

                std::vector<char> ref_host(out_b);
                DevBuf<float> dxg{size_t(n) * size_t(cols)};
                DevBuf<char> dyg{size_t(n) * size_t(rows) * elem_b};
                for (int g = 0; g < groups; ++g) {
                    std::vector<float> hxg(size_t(n) * size_t(cols));
                    for (int t = 0; t < n; ++t) {
                        std::memcpy(hxg.data() + size_t(t) * size_t(cols),
                                    x.data() + (size_t(t) * size_t(groups) + size_t(g)) * size_t(cols),
                                    size_t(cols) * sizeof(float));
                    }
                    dxg.put(hxg);
                    fmt->project_a8(slices[size_t(g)], dxg.p, dyg.p, mode, n, nullptr, nullptr, nullptr);
                    ck(cudaDeviceSynchronize());
                    std::vector<char> hyg(size_t(n) * size_t(rows) * elem_b);
                    ck(cudaMemcpy(hyg.data(), dyg.p, hyg.size(), cudaMemcpyDeviceToHost));
                    for (int t = 0; t < n; ++t) {
                        std::memcpy(ref_host.data() + (size_t(t) * size_t(groups) + size_t(g)) * size_t(rows) * elem_b,
                                    hyg.data() + size_t(t) * size_t(rows) * elem_b,
                                    size_t(rows) * elem_b);
                    }
                }
                std::vector<char> got_all(off + out_b + guard_b);
                ck(cudaMemcpy(got_all.data(), dy_grp.p, got_all.size(), cudaMemcpyDeviceToHost));
                CHK(std::memcmp(got_all.data() + off, ref_host.data(), out_b) == 0);
                for (size_t i = 0; i < off; ++i) CHK(uint8_t(got_all[i]) == 0x5Au);
                for (size_t i = off + out_b; i < got_all.size(); ++i) CHK(uint8_t(got_all[i]) == 0x5Au);
            }
        }

        if (test_graph) {
            const int gn = graph_n;
            const size_t gn_elems = size_t(gn) * size_t(groups) * size_t(rows);
            const size_t gn_ws = fmt->grouped_slices_a8_workspace_bytes(slices.data(), groups, gn);
            DevBuf<char> dws_g{gn_ws + 2u};
            const auto x1 = make_inputs(groups * cols, gn, seed++);
            const auto x2 = make_inputs(groups * cols, gn, seed++);
            DevBuf<float> dxg{x1.size()}, dyg_gr{gn_elems}, dyg_eg{gn_elems};
            dxg.put(x1);
            ck(cudaStreamSynchronize(nullptr));

            CHK(fmt->grouped_slices_project_a8(slices.data(), groups, dxg.p, dyg_eg.p, A8OutMode::F32, gn, nullptr,
                                               nullptr));
            ck(cudaDeviceSynchronize());
            ck(cudaMemset(dws_g.p, 0xFF, gn_ws + 2u));
            ck(cudaMemset(dyg_gr.p, 0x5A, gn_elems * sizeof(float)));

            cudaStream_t gs = nullptr;
            ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gx = nullptr;
            ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
            CHK(fmt->grouped_slices_project_a8(slices.data(), groups, dxg.p, dyg_gr.p, A8OutMode::F32, gn, gs,
                                               dws_g.p + 1));
            ck(cudaStreamEndCapture(gs, &gr));
            ck(cudaGraphInstantiate(&gx, gr, 0));
            ck(cudaGraphLaunch(gx, gs));
            ck(cudaStreamSynchronize(gs));
            const auto g1 = dyg_gr.get(gn_elems), e1 = dyg_eg.get(gn_elems);
            CHK(std::memcmp(g1.data(), e1.data(), gn_elems * sizeof(float)) == 0);
            ck(cudaMemset(dws_g.p, 0xFF, gn_ws + 2u));
            ck(cudaMemset(dyg_gr.p, 0x5A, gn_elems * sizeof(float)));
            ck(cudaMemcpyAsync(dxg.p, x2.data(), x2.size() * sizeof(float), cudaMemcpyHostToDevice, gs));
            ck(cudaGraphLaunch(gx, gs));
            ck(cudaStreamSynchronize(gs));
            CHK(fmt->grouped_slices_project_a8(slices.data(), groups, dxg.p, dyg_eg.p, A8OutMode::F32, gn, gs,
                                               dws_g.p));
            ck(cudaStreamSynchronize(gs));
            const auto g2 = dyg_gr.get(gn_elems), e2 = dyg_eg.get(gn_elems);
            CHK(std::memcmp(g2.data(), e2.data(), gn_elems * sizeof(float)) == 0);

            bool threw_cap = false;
            ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
            try {
                (void) fmt->grouped_slices_project_a8(slices.data(), groups, dxg.p, dyg_gr.p, A8OutMode::F32, gn, gs,
                                                      nullptr);
            } catch (const std::runtime_error &) {
                threw_cap = true;
            }
            cudaGraph_t tmp_g = nullptr;
            (void) cudaStreamEndCapture(gs, &tmp_g);
            if (tmp_g) (void) cudaGraphDestroy(tmp_g);
            CHK(threw_cap);

            ck(cudaGraphExecDestroy(gx));
            ck(cudaGraphDestroy(gr));
            ck(cudaStreamDestroy(gs));
        }
    };

    // All 16 FITQ 2.0 dense formats on a compact grouped case.
    for (uint8_t code : {kFitqCodePlain8, kFitqCodeFq0p5, kFitqCodeFq0p75, kFitqCodeFq1, kFitqCodeFq1p25,
                         kFitqCodeFq1p5, kFitqCodeFq1p75, kFitqCodeFq2, kFitqCodeFq2p5, kFitqCodeFq3,
                         kFitqCodeFq3p5, kFitqCodeFq4, kFitqCodeFq4p5, kFitqCodeFq5, kFitqCodeFq5p5, kFitqCodeFq6}) {
        run_grouped_case(code, 2, 128, 128, true, false, {3}, false, false);
    }
    run_grouped_case(kFitqCodePlain8, 8, 256,  512,  true,  false, {1, 4, 6, 8}, true,  true);
    run_grouped_case(kFitqCodePlain8, 4, 128,  256,  false, true,  {1, 6},       true,  false);
    // Uneven multi-iter K-loop (nb=5) grouped plain8 fused rot_out=false with n=5 graph replay & per-slice parity.
    run_grouped_case(kFitqCodePlain8, 4, 256,  640,  false, true,  {1, 5},       false, true, 5);
    run_grouped_case(kFitqCodeFq6,    8, 256,  4096, true,  false, {1, 6},       false, true);
    run_grouped_case(kFitqCodeFq6,    4, 128,  512,  false, false, {1, 2, 3, 4}, true,  false);
    // Clamped HIP split-K buckets in grouped_slices_project_a8: 1024x4096 (splits=4) & 2048x4096 (splits=1 fused).
    run_grouped_case(kFitqCodeFq5,    2, 1024, 4096, false, false, {2, 3, 4},    false, false);
    run_grouped_case(kFitqCodeFq5,    2, 2048, 4096, false, false, {2, 3, 4},    false, false);
    // fq5: non-zero negative centre shift + HIP KW=4 + splits=2 + rot_out=1 + 4-warp epilogue (6*8*8=384>=328)
    run_grouped_case(kFitqCodeFq5,    8, 1024, 2688, false, false, {6},          false, false);
    // fq4: non-zero positive centre shift + HIP KW=4 (nb=12>10) + splits=1 + rot_out=128
    run_grouped_case(kFitqCodeFq4,    2, 256,  1536, true,  false, {2, 7},       false, false);
    // max 16 groups + rows=384 (%512 != 0) at n=8 -> 4-warp epilogue + row0>=rows tail guard
    run_grouped_case(kFitqCodePlain8, kV2MaxGroupedSlices, 384, 128, true, false, {8}, false, false);

    // Negative / rejection contracts.
    {
        const WeightFormat * fp8 = weight_format(GGML_FITQ2_PLAIN8);
        const WeightFormat * fq6 = weight_format(GGML_FITQ2_FQ6);
        OwnedPool pool;
        auto r0 = make_v2_payload(kFitqCodePlain8, 128, 128, true,  false, seed++);
        auto r1 = make_v2_payload(kFitqCodePlain8, 128, 128, false, false, seed++);
        auto r2 = make_v2_payload(kFitqCodePlain8, 256, 128, true,  false, seed++);
        auto r3 = make_v2_payload(kFitqCodePlain8, 128, 256, true,  false, seed++);
        auto r4 = make_v2_payload(kFitqCodeFq6,    128, 128, true,  false, seed++);
        Mat m0 = fp8->load(r0, 128, 128, pool.uploader(), nullptr);
        Mat m1 = fp8->load(r1, 128, 128, pool.uploader(), nullptr);
        Mat m2 = fp8->load(r2, 256, 128, pool.uploader(), nullptr);
        Mat m3 = fp8->load(r3, 128, 256, pool.uploader(), nullptr);
        Mat m4 = fq6->load(r4, 128, 128, pool.uploader(), nullptr);
        Mat m_bad_layout = m0; m_bad_layout.layout = (32u << 8) | 7u;
        Mat m_bad_aux = m0; m_bad_aux.aux = static_cast<const char *>(m0.aux) + 4;
        std::vector<Mat> ok2 = {m0, m0}, bad_rot = {m0, m1}, bad_r = {m0, m2}, bad_c = {m0, m3}, bad_t = {m0, m4};
        std::vector<Mat> bad_lay = {m_bad_layout, m_bad_layout}, bad_aux = {m_bad_aux, m_bad_aux};
        std::vector<Mat> too_many(kV2MaxGroupedSlices + 1, m0);
        CHK(!fp8->grouped_slices_a8_supported(nullptr, 2));
        CHK(!fp8->grouped_slices_a8_supported(ok2.data(), 1));
        CHK(!fp8->grouped_slices_a8_supported(too_many.data(), kV2MaxGroupedSlices + 1));
        CHK(!fp8->grouped_slices_a8_supported(bad_rot.data(), 2));
        CHK(!fp8->grouped_slices_a8_supported(bad_r.data(), 2));
        CHK(!fp8->grouped_slices_a8_supported(bad_c.data(), 2));
        CHK(!fp8->grouped_slices_a8_supported(bad_t.data(), 2));
        CHK(!fp8->grouped_slices_a8_supported(bad_lay.data(), 2));
        CHK(!fp8->grouped_slices_a8_supported(bad_aux.data(), 2));
        CHK(fp8->grouped_slices_a8_workspace_bytes(bad_lay.data(), 2, 1) == 0u);
        CHK(fp8->grouped_slices_a8_workspace_bytes(ok2.data(), 2, 0) == 0u);

        DevBuf<char> dx{256 * sizeof(float) + 8u}, dy{256 * sizeof(float) + 8u};
        ck(cudaMemset(dy.p, 0x3C, 256 * sizeof(float) + 8u));
        const auto * xf = reinterpret_cast<const float *>(dx.p);
        CHK(!fp8->grouped_slices_project_a8(ok2.data(), 2, xf, dy.p, A8OutMode::F32, 0, nullptr));
        CHK(!fp8->grouped_slices_project_a8(ok2.data(), 2, xf, dy.p, A8OutMode::F32, 9, nullptr));
        CHK(!fp8->grouped_slices_project_a8(ok2.data(), 2, nullptr, dy.p, A8OutMode::F32, 1, nullptr));
        CHK(!fp8->grouped_slices_project_a8(ok2.data(), 2, xf, nullptr, A8OutMode::F32, 1, nullptr));
        CHK(!fp8->grouped_slices_project_a8(bad_rot.data(), 2, xf, dy.p, A8OutMode::F32, 1, nullptr));
        CHK(!fp8->grouped_slices_project_a8(ok2.data(), 2, xf, dy.p, static_cast<A8OutMode>(99), 1, nullptr));
        CHK(!fp8->grouped_slices_project_a8(ok2.data(), 2, reinterpret_cast<const float *>(dx.p + 1), dy.p,
                                            A8OutMode::F32, 1, nullptr));
        CHK(!fp8->grouped_slices_project_a8(ok2.data(), 2, xf, dy.p + 2, A8OutMode::F32, 1, nullptr));
        CHK(!fp8->grouped_slices_project_a8(ok2.data(), 2, xf, dy.p + 1, A8OutMode::BF16, 1, nullptr));
        std::vector<uint8_t> hb(256 * sizeof(float) + 8u);
        ck(cudaMemcpy(hb.data(), dy.p, hb.size(), cudaMemcpyDeviceToHost));
        for (uint8_t b : hb) CHK(b == 0x3Cu);
    }

    std::fprintf(stderr, "fitq2-hip: grouped_slices_project_a8 (all 16 codes, KW=2/4, centre_shift, 4-warp, graph, contracts) OK\n");
}

void test_plain8_wmma8_edges() {
    const WeightFormat * fmt = weight_format(GGML_FITQ2_PLAIN8);
    CHK(fmt != nullptr);
    uint32_t seed = 41000u;

    // Cover nb={1, 3, 5} (3 idle K-warps, 1 idle K-warp, multi-iter uneven tail), rot_out={false, true},
    // rot_in={false, true}, simultaneous +4B weight & act.q misalignment, poisoned workspace/output canaries,
    // trailing act.amax (NaN) / act.q contamination detection across n=8..1, fused vs unfused bitwise parity,
    // unfused multi-tile n=9, single-slice HIP graph replay, and an independent modulo-4 pairwise oracle.
    static constexpr struct { int rows; int cols; bool rot_in; bool rot_out; } kCases[] = {
        {128, 128, false, false},  // nb=1, fused, single active K-warp
        {128, 384, true,  false},  // nb=3, fused, 3 active + 1 idle K-warp
        {256, 640, true,  true},   // nb=5, rotated, multi-iter uneven tail
    };

    for (const auto & tc : kCases) {
        const auto raw = make_v2_payload(kFitqCodePlain8, tc.rows, tc.cols, tc.rot_out, false, seed++, nullptr, tc.rot_in);
        OwnedPool pool;
        const Mat m = fmt->load(raw, tc.rows, tc.cols, pool.uploader(), nullptr);
        const int nb = tc.cols >> 7;
        const auto x8 = make_inputs(tc.cols, 8, seed++);
        DevBuf<float> d_x8{x8.size()};
        d_x8.put(x8);

        const auto ref8 = dense_cpu_ref(raw, x8, tc.rows, tc.cols, 8);

        const size_t act_b = fmt->a8_act_bytes(tc.cols, 8);
        DevBuf<char> d_act8{act_b};
        A8Act act16 = fmt->a8_act_view(d_act8.p, tc.cols, 8);
        fmt->act_a8(m, d_x8.p, 8, tc.cols, act16, nullptr);

        const size_t y8_elems = 8u * size_t(tc.rows);
        const size_t ws8_b = fmt->a8_workspace_bytes(m, 8, true);
        DevBuf<char> d_ws{ws8_b};
        if (ws8_b) ck(cudaMemset(d_ws.p, 0xA5, ws8_b));
        DevBuf<float> d_y8{y8_elems};
        fmt->project_a8(m, nullptr, d_y8.p, A8OutMode::F32, 8, nullptr, ws8_b ? d_ws.p : nullptr, &act16);
        ck(cudaDeviceSynchronize());
        const auto y8_aligned = d_y8.get(y8_elems);
        CHK(max_abs_finite(y8_aligned, ref8) < 1e-2);

        // Simultaneously misalign weight (+4B) AND act.q (+4B); run descending n = 8..1 with poisoned
        // workspace (0xA5, tail checked) and output canary (0x5A, tail checked), plus poisoned trailing
        // act.amax (NaN) and act.q (0x7F) for n < 8 to detect contamination of active outputs.
        const size_t w_bytes = size_t(tc.rows) * size_t(tc.cols);
        DevBuf<char> d_wpad{w_bytes + 4u};
        ck(cudaMemcpy(d_wpad.p + 4, m.p, w_bytes, cudaMemcpyDeviceToDevice));
        Mat m_unaligned = m;
        m_unaligned.p = d_wpad.p + 4;
        DevBuf<char> d_act_u{act_b + 4u};
        A8Act act_unaligned = fmt->a8_act_view(d_act_u.p + 4, tc.cols, 8);
        fmt->act_a8(m_unaligned, d_x8.p, 8, tc.cols, act_unaligned, nullptr);

        DevBuf<char> d_y_n{y8_elems * sizeof(float)};
        std::vector<uint8_t> got_bytes(y8_elems * sizeof(float));
        std::vector<uint8_t> ws_bytes(ws8_b);
        for (int n = 8; n >= 1; --n) {
            if (n < 8) {
                ck(cudaMemset(act_unaligned.amax + size_t(n) * size_t(nb), 0xFF, size_t(nb) * sizeof(float)));
                ck(cudaMemset(act_unaligned.q + size_t(n) * size_t(tc.cols), 0x7F, size_t(tc.cols)));
            }
            if (ws8_b) ck(cudaMemset(d_ws.p, 0xA5, ws8_b));
            ck(cudaMemset(d_y_n.p, 0x5A, got_bytes.size()));
            const size_t wsn_b = fmt->a8_workspace_bytes(m_unaligned, n, true);
            fmt->project_a8(m_unaligned, nullptr, d_y_n.p, A8OutMode::F32, n, nullptr,
                            wsn_b ? d_ws.p : nullptr, &act_unaligned);
            ck(cudaDeviceSynchronize());
            ck(cudaMemcpy(got_bytes.data(), d_y_n.p, got_bytes.size(), cudaMemcpyDeviceToHost));
            const size_t active_b = size_t(n) * size_t(tc.rows) * sizeof(float);
            CHK(std::memcmp(got_bytes.data(), y8_aligned.data(), active_b) == 0);
            for (size_t i = active_b; i < got_bytes.size(); ++i) CHK(got_bytes[i] == 0x5Au);
            if (ws8_b > wsn_b) {
                ck(cudaMemcpy(ws_bytes.data(), d_ws.p, ws8_b, cudaMemcpyDeviceToHost));
                for (size_t i = wsn_b; i < ws8_b; ++i) CHK(ws_bytes[i] == 0xA5u);
            }
        }

        // Direct bitwise fused vs explicit unfused (v2_mma_plain8(..., accum, nullptr) + v2_epilogue).
        if (!tc.rot_out && tc.cols == 384) {
            DevBuf<float> d_acc{y8_elems}, d_yu{y8_elems};
            ck(cudaMemset(d_acc.p, 0xFF, y8_elems * sizeof(float)));
            ck(cudaMemset(d_yu.p, 0x5A, y8_elems * sizeof(float)));
            v2_mma_plain8(m, act16, 8, 8, 1, d_acc.p, nullptr, A8OutMode::F32, nullptr);
            v2_epilogue(m, d_acc.p, d_yu.p, A8OutMode::F32, 8, 1, nullptr);
            ck(cudaDeviceSynchronize());
            const auto yu = d_yu.get(y8_elems);
            CHK(std::memcmp(yu.data(), y8_aligned.data(), y8_elems * sizeof(float)) == 0);
        }

        // Explicit unfused multi-tile (tokens=9, blockIdx.y>0, accum!=nullptr) bitwise vs per-token n=1.
        if (tc.rot_out && tc.cols == 640) {
            const int n9 = 9;
            const auto x9 = make_inputs(tc.cols, n9, seed++);
            DevBuf<float> d_x9{x9.size()}, d_acc9{size_t(n9) * size_t(tc.rows)}, d_y9{size_t(n9) * size_t(tc.rows)};
            d_x9.put(x9);
            DevBuf<char> d_act9{fmt->a8_act_bytes(tc.cols, n9)};
            A8Act act9 = fmt->a8_act_view(d_act9.p, tc.cols, n9);
            fmt->act_a8(m, d_x9.p, n9, tc.cols, act9, nullptr);
            ck(cudaMemset(d_acc9.p, 0xFF, size_t(n9) * size_t(tc.rows) * sizeof(float)));
            v2_mma_plain8(m, act9, n9, 8, 1, d_acc9.p, nullptr, A8OutMode::F32, nullptr);
            v2_epilogue(m, d_acc9.p, d_y9.p, A8OutMode::F32, n9, 1, nullptr);
            ck(cudaDeviceSynchronize());
            const auto y9 = d_y9.get(size_t(n9) * size_t(tc.rows));
            const size_t ws1_b = fmt->a8_workspace_bytes(m, 1, false);
            DevBuf<char> d_ws1{ws1_b};
            DevBuf<float> d_y1{size_t(tc.rows)};
            for (int t = 0; t < n9; ++t) {
                if (ws1_b) ck(cudaMemset(d_ws1.p, 0xA5, ws1_b));
                fmt->project_a8(m, d_x9.p + size_t(t) * size_t(tc.cols), d_y1.p, A8OutMode::F32, 1, nullptr,
                                ws1_b ? d_ws1.p : nullptr, nullptr);
                ck(cudaDeviceSynchronize());
                const auto y1 = d_y1.get(size_t(tc.rows));
                CHK(std::memcmp(y9.data() + size_t(t) * size_t(tc.rows), y1.data(),
                                size_t(tc.rows) * sizeof(float)) == 0);
            }
        }

        // Single-slice HIP graph capture & 2-input replay for fused (rot_out=false) and unfused (rot_out=true).
        if (tc.cols == 384 || tc.cols == 640) {
            const int gn = 6;
            const size_t gn_elems = size_t(gn) * size_t(tc.rows);
            const size_t gn_ws = fmt->a8_workspace_bytes(m, gn, false);
            DevBuf<char> d_gws{gn_ws};
            const auto x2 = make_inputs(tc.cols, gn, seed++);
            DevBuf<float> d_xg{size_t(gn) * size_t(tc.cols)}, d_yg{gn_elems}, d_ye{gn_elems};
            ck(cudaMemcpy(d_xg.p, x8.data(), size_t(gn) * size_t(tc.cols) * sizeof(float), cudaMemcpyHostToDevice));
            if (gn_ws) ck(cudaMemset(d_gws.p, 0xA5, gn_ws));
            fmt->project_a8(m, d_xg.p, d_ye.p, A8OutMode::F32, gn, nullptr, gn_ws ? d_gws.p : nullptr, nullptr);
            ck(cudaDeviceSynchronize());
            if (gn_ws) ck(cudaMemset(d_gws.p, 0xFF, gn_ws));
            ck(cudaMemset(d_yg.p, 0x5A, gn_elems * sizeof(float)));

            cudaStream_t gs = nullptr;
            ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gx = nullptr;
            ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
            fmt->project_a8(m, d_xg.p, d_yg.p, A8OutMode::F32, gn, gs, gn_ws ? d_gws.p : nullptr, nullptr);
            ck(cudaStreamEndCapture(gs, &gr));
            ck(cudaGraphInstantiate(&gx, gr, 0));
            ck(cudaGraphLaunch(gx, gs));
            ck(cudaStreamSynchronize(gs));
            const auto yg1 = d_yg.get(gn_elems), ye1 = d_ye.get(gn_elems);
            CHK(std::memcmp(yg1.data(), ye1.data(), gn_elems * sizeof(float)) == 0);
            CHK(std::memcmp(yg1.data(), y8_aligned.data(), gn_elems * sizeof(float)) == 0);

            if (gn_ws) ck(cudaMemset(d_gws.p, 0xFF, gn_ws));
            ck(cudaMemset(d_yg.p, 0x5A, gn_elems * sizeof(float)));
            ck(cudaMemcpyAsync(d_xg.p, x2.data(), x2.size() * sizeof(float), cudaMemcpyHostToDevice, gs));
            ck(cudaGraphLaunch(gx, gs));
            ck(cudaStreamSynchronize(gs));
            const auto yg2 = d_yg.get(gn_elems);
            if (gn_ws) ck(cudaMemset(d_gws.p, 0xA5, gn_ws));
            fmt->project_a8(m, d_xg.p, d_ye.p, A8OutMode::F32, gn, gs, gn_ws ? d_gws.p : nullptr, nullptr);
            ck(cudaStreamSynchronize(gs));
            const auto ye2 = d_ye.get(gn_elems);
            CHK(std::memcmp(yg2.data(), ye2.data(), gn_elems * sizeof(float)) == 0);

            ck(cudaGraphExecDestroy(gx));
            ck(cudaGraphDestroy(gr));
            ck(cudaStreamDestroy(gs));
        }
    }

    // Independent 5-block reduction-order oracle: exact block contributions [2^25, 1, -2^25, 1, 1] (unit scale).
    // Sequential CPU sum yields 2.0f; modulo-4 left-fold or modulo-8 yields 1.0f; modulo-4 pairwise
    // ((s0+s1)+(s2+s3)) uniquely yields exact +0.0f on both fused and explicit unfused paths.
    {
        const int rows = 128, cols = 640;
        size_t stream_off = 0u;
        auto raw = make_plain8_unit_payload(rows, cols, stream_off);
        std::memset(raw.data() + stream_off, 0x80, size_t(rows) * size_t(cols));  // weight 0 after XOR 0x80
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < 5; ++b) {
                raw[stream_off + size_t(r) * size_t(cols) + size_t(b * 128 + 1)] = char(uint8_t(0x81u));  // +1
            }
        }
        OwnedPool pool;
        const Mat m = fmt->load(raw, rows, cols, pool.uploader(), nullptr);
        std::vector<float> x1(size_t(cols), 0.0f);
        static constexpr float kVal[5] = {33554432.0f, 1.0f, -33554432.0f, 1.0f, 1.0f};
        for (int b = 0; b < 5; ++b) {
            const float mag = std::fabs(kVal[b]);
            x1[size_t(b * 128 + 0)] = 127.0f * mag;  // exact in BF16 -> step = mag
            x1[size_t(b * 128 + 1)] = kVal[b];       // q[1] = +-1 -> dot * step = kVal[b]
        }
        std::vector<float> ref_cpu(size_t(rows), 0.0f);
        fitq2_a8_block128_matvec(raw, x1.data(), ref_cpu.data(), rows, cols);
        for (float v : ref_cpu) CHK(v == 2.0f);

        std::vector<float> x8(8u * size_t(cols));
        for (int t = 0; t < 8; ++t) std::memcpy(x8.data() + size_t(t) * size_t(cols), x1.data(), size_t(cols) * sizeof(float));
        DevBuf<float> d_x8{x8.size()};
        d_x8.put(x8);
        DevBuf<char> d_act{fmt->a8_act_bytes(cols, 8)};
        A8Act act = fmt->a8_act_view(d_act.p, cols, 8);
        fmt->act_a8(m, d_x8.p, 8, cols, act, nullptr);
        const uint32_t pos_zero = 0u;
        for (int n : {1, 5, 8}) {
            const size_t ne = size_t(n) * size_t(rows);
            DevBuf<float> d_yf{ne}, d_acc{ne}, d_yu{ne};
            ck(cudaMemset(d_yf.p, 0x5A, ne * sizeof(float)));
            ck(cudaMemset(d_acc.p, 0xFF, ne * sizeof(float)));
            ck(cudaMemset(d_yu.p, 0x5A, ne * sizeof(float)));
            v2_mma_plain8(m, act, n, 8, 1, nullptr, d_yf.p, A8OutMode::F32, nullptr);
            v2_mma_plain8(m, act, n, 8, 1, d_acc.p, nullptr, A8OutMode::F32, nullptr);
            v2_epilogue(m, d_acc.p, d_yu.p, A8OutMode::F32, n, 1, nullptr);
            ck(cudaDeviceSynchronize());
            for (const auto & got : {d_yf.get(ne), d_yu.get(ne)}) {
                for (float v : got) CHK(std::memcmp(&v, &pos_zero, sizeof(uint32_t)) == 0);
            }
        }
    }

    std::fprintf(stderr, "fitq2-hip: plain8 wmma8 edges (nb=1/3/5, +4B w+act, poisoned ws/tail/amax, fused/unfused, n=9, graph, mod-4 oracle) OK\n");
}

void test_expert_dedup_wmma_edges() {
    // Exercise hybrid sudot4 (cols 1..3) + double-buffered WMMA (cols 4..8) fitq2_expert_dedup_k edges:
    //   - nb=1 (cols=128, single Block-128: has_next_b==false), nb=3 (cols=384, odd ping-pong),
    //     nb=12 (cols=1536, splits=2 -> 6 blocks/split, NemoChonk down shape),
    //   - all 4 (FixedCode>=0 vs -1) x (has_centre false vs true) arms: fq3p5, fq4, fq5, fq6,
    //   - every dedup width cols = 1..8, poisoned inactive dedup-map lanes (-999999),
    //     empty/negative sentinel groups (cols=0, slot=-1), 0x3F-poisoned act.sum independence on fq3p5,
    //     and bitwise flat == dedup parity.
    const WeightFormat * fmt = weight_format(GGML_FITQ2_EXPS);
    CHK(fmt != nullptr);
    OwnedPool pool;
    constexpr int kS = tqllm_cuda::kDedupStride;
    constexpr int kC = tqllm_cuda::kDedupCols;
    constexpr int kGroups = kC + 2;
    constexpr float kSent = -19.25f;
    static constexpr uint8_t kCodes[4] = {kFitqCodeFq3p5, kFitqCodeFq4, kFitqCodeFq5, kFitqCodeFq6};
    constexpr int E = 4, rows = 256, topk = 1, active_a = 36, total = 38;

    // Assign group widths w=1..8 cycling through {fq3p5, fq4, fq5, fq6}, plus sentinel groups.
    std::vector<int> h_slots(static_cast<size_t>(total), -1);
    std::vector<int> h_dmap(size_t(kGroups) * size_t(kS), -999999);
    int a_cur = 0;
    for (int w = 1; w <= kC; ++w) {
        const int g = w - 1;
        const int e = g % E;
        int * rec = h_dmap.data() + size_t(g) * size_t(kS);
        rec[0] = e;
        rec[1] = w;
        for (int c = 0; c < w; ++c) {
            h_slots[size_t(a_cur)] = e;
            rec[2 + c] = a_cur;
            rec[2 + kC + c] = a_cur;
            ++a_cur;
        }
    }
    h_dmap[size_t(kC + 0) * size_t(kS) + 0] = -1;
    h_dmap[size_t(kC + 0) * size_t(kS) + 1] = 4;
    h_dmap[size_t(kC + 1) * size_t(kS) + 0] = 0;
    h_dmap[size_t(kC + 1) * size_t(kS) + 1] = 0;
    CHK(a_cur == active_a);

    DevBuf<int> d_slots{h_slots.size()}, d_dmap{h_dmap.size()};
    d_slots.put(h_slots);
    d_dmap.put(h_dmap);
    const std::vector<float> init_y(size_t(total) * size_t(rows), kSent);
    DevBuf<float> d_yf{init_y.size()}, d_yd{init_y.size()};
    A8ExpertRoutes rf{}; rf.slots = d_slots.p; rf.tokens = total; rf.topk = topk;
    A8ExpertRoutes rd = rf; rd.dedup = d_dmap.p; rd.dedup_groups = kGroups;

    uint32_t seed = 29000u;
    for (int cols : {128, 384, 1536}) {
        CHK(v2_decode_splits(rows, cols, total, 1) == (cols == 1536 ? 2 : 1));
        std::vector<uint8_t> signs(size_t(cols / 8));
        for (size_t i = 0; i < signs.size(); ++i) signs[i] = uint8_t((seed + i * 37u) & 255u);
        std::vector<std::vector<char>> raws(static_cast<size_t>(E));
        size_t sb = 0;
        for (int e = 0; e < E; ++e) {
            raws[size_t(e)] = make_v2_payload(kCodes[e], rows, cols, (e & 1) != 0, true, seed++, &signs);
            sb = std::max(sb, raws[size_t(e)].size());
        }
        const auto bank = pack_padded_bank(raws, sb);
        DevBuf<char> d_bank{bank.size()};
        d_bank.put(bank);
        Mat mb{d_bank.p, GGML_FITQ2_EXPS, E * rows, cols, nullptr, fmt, nullptr, uint32_t(sb)};
        const Mat m_in = fmt->load_a8_input(raws[0], cols, pool.uploader(), nullptr);

        const auto x = make_inputs(cols, total, seed++);
        DevBuf<float> d_x{x.size()};
        d_x.put(x);
        DevBuf<char> d_act{fmt->a8_act_bytes(cols, total)};
        A8Act shared = fmt->a8_act_view(d_act.p, cols, total);
        fmt->act_a8(m_in, d_x.p, total, cols, shared, nullptr);

        d_yf.put(init_y);
        d_yd.put(init_y);
        const size_t ex_b = fmt->expert_a8_extra_bytes(rows, cols, rf, false);
        DevBuf<char> d_ex{ex_b};
        if (ex_b) ck(cudaMemset(d_ex.p, 0xFF, ex_b));
        fmt->expert_gateup_a8(mb, {}, rows, nullptr, rf, {d_yf.p}, {}, false, nullptr, nullptr, shared, ex_b ? d_ex.p : nullptr);
        if (ex_b) ck(cudaMemset(d_ex.p, 0xFF, ex_b));
        fmt->expert_gateup_a8(mb, {}, rows, nullptr, rd, {d_yd.p}, {}, false, nullptr, nullptr, shared, ex_b ? d_ex.p : nullptr);
        ck(cudaDeviceSynchronize());

        const auto yf = d_yf.get(init_y.size());
        const auto yd = d_yd.get(init_y.size());
        CHK(std::memcmp(yf.data(), yd.data(), yf.size() * sizeof(float)) == 0);
        CHK(std::memcmp(&yd[size_t(active_a) * size_t(rows)], init_y.data(),
                        size_t(total - active_a) * size_t(rows) * sizeof(float)) == 0);
        for (int a : {0, 1, 5, 11, 20, 35}) {
            std::vector<float> ref(static_cast<size_t>(rows));
            fitq2_a8_block128_matvec(raws[size_t(h_slots[size_t(a)])], x.data() + size_t(a) * size_t(cols),
                                     ref.data(), rows, cols);
            std::vector<float> got(yd.begin() + ptrdiff_t(a * rows), yd.begin() + ptrdiff_t((a + 1) * rows));
            CHK(max_abs_finite(got, ref) < 5e-3);
        }

        // Poison act.sum with 0x3F (1,061,109,567) on cols=384 and compare against unpoisoned yf to verify
        // numerical independence from act.sum on kHasCentre==false (fq3p5 slot 0 at widths 1 and 5).
        if (cols == 384) {
            ck(cudaMemset(shared.sum, 0x3F, size_t(total) * size_t(cols >> 7) * sizeof(int)));
            d_yd.put(init_y);
            fmt->expert_gateup_a8(mb, {}, rows, nullptr, rd, {d_yd.p}, {}, false, nullptr, nullptr, shared, ex_b ? d_ex.p : nullptr);
            ck(cudaDeviceSynchronize());
            const auto yp = d_yd.get(init_y.size());
            for (int a = 0; a < active_a; ++a) {
                if (h_slots[size_t(a)] == 0) {
                    CHK(std::memcmp(&yp[size_t(a) * size_t(rows)], &yf[size_t(a) * size_t(rows)],
                                    size_t(rows) * sizeof(float)) == 0);
                }
            }
        }
    }
    std::fprintf(stderr, "fitq2-hip: expert dedup hybrid/wmma edges (nb=1/3/12, w=1..8, fq3p5/4/5/6, poisoned lanes/sum) OK\n");
}

}  // namespace

int main() {
    if (tqllm::hip_select_wave32_device() < 0) {
        std::puts("SKIP: no wave32 RDNA3/RDNA4 HIP device available");
        return 77;
    }
    test_async_alloc_interleave_and_capture();
    test_dense_all_16_codes();
    test_grouped_slices_a8();
    test_plain8_wmma8_edges();
    test_routed_experts_mixed_codes();
    test_expert_dedup_wmma_edges();
    test_splits_and_half_interfaces();
    test_fitq2_nemochonk_e2e();
    std::puts("PASS: fitq2-hip");
    return 0;
}
