#include "dequant.hpp"
#include "device_caps.hpp"
#include "fitq2.hpp"
#include "fitq_codec.hpp"
#include "fitq_mat.hpp"
#include "fitq_v2.hpp"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tqllm;
using namespace tqllm::fitq;

void check(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("FITQ2 test failed: " + msg);
}

void ck(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(std::string("FITQ2 test CUDA error: ") + cudaGetErrorString(err));
}

template<class Fn>
void expect_throw(Fn && fn, const char * label) {
    bool threw = false;
    try { fn(); } catch (const std::exception &) { threw = true; }
    check(threw, std::string("expected throw: ") + label);
}

template<class T>
struct DevBuf {
    T * p = nullptr;
    explicit DevBuf(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T))); }
    ~DevBuf() { cudaFree(p); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void put(std::span<const T> x) {
        if (!x.empty()) ck(cudaMemcpy(p, x.data(), x.size_bytes(), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        std::vector<T> out(n);
        if (n) ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

struct OwnedPool {
    std::vector<void *> ptrs;
    ~OwnedPool() { for (void * p : ptrs) cudaFree(p); }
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

std::vector<char> make_v2_payload(uint8_t code, int rows, int cols, bool rot_out, bool expert_slot, uint32_t seed,
                                  const std::vector<uint8_t> * fixed_in_signs = nullptr) {
    std::mt19937 rng(seed);
    FitqMat hdr{};
    hdr.code = code;
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(cols);
    hdr.rot_in_log2 = 7;
    hdr.rot_out_log2 = rot_out ? 7 : 0;
    hdr.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (rot_out ? kFitqFlagOutSign : 0u));
    hdr.sign_bytes = uint32_t(cols / 8);
    hdr.row_scale_bytes = uint32_t(rows) * 4u;
    hdr.out_sign_bytes = rot_out ? uint32_t(rows / 8) : 0u;
    hdr.unit = code == 3 ? 0.14546478f : (code == 5 ? 0.03301749f : 0.03549775f);
    hdr.centre = fitq_code_centre(code);
    const size_t tile_b = fitq_tile_bytes(code);
    const size_t tiles = size_t(rows / 16) * size_t(cols / 16);
    hdr.stream_bytes = uint32_t(tiles * tile_b);
    const size_t stream_off = fitq_stream_offset(hdr, false);
    const size_t total = expert_slot ? size_t(fitq2_slot_bytes(hdr)) : (stream_off + hdr.stream_bytes);
    hdr.slot_bytes = expert_slot ? uint32_t(total) : 0u;

    std::vector<char> raw(total, 0);
    std::memcpy(raw.data(), &hdr, sizeof hdr);
    size_t off = sizeof hdr;
    if (fixed_in_signs) {
        check(fixed_in_signs->size() == hdr.sign_bytes, "fixed_in_signs size");
        std::memcpy(raw.data() + off, fixed_in_signs->data(), hdr.sign_bytes);
    } else {
        for (size_t i = 0; i < hdr.sign_bytes; ++i) raw[off + i] = char(rng() & 255u);
    }
    off += hdr.sign_bytes;
    std::uniform_real_distribution<float> sdist(0.05f, 0.35f);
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

std::vector<float> make_inputs(int cols, int tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> x(size_t(cols) * size_t(tokens));
    for (float & v : x) v = dist(rng);
    return x;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    check(a.size() == b.size(), "size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

std::vector<float> bf16_to_f32(const std::vector<__nv_bfloat16> & v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

void test_dense_codes_and_shapes() {
    std::printf("-- test_dense_codes_and_shapes --\n");
    struct Case { uint32_t type; uint8_t code; int rows; int cols; bool rot_out; std::vector<int> ns; };
    const std::vector<Case> cases = {
        {GGML_FITQ2_FQ3P5, 3, 256, 256, true, {1, 4, 8, 9, 32, 40}},
        {GGML_FITQ2_FQ5,   5, 256, 2048, true, {1, 8, 17}},
        {GGML_FITQ2_FQ5,   5, 128, 22528, true, {1, 3, 12}},   // cols > 8192 (dense w2)
        {GGML_FITQ2_FQ6,   kFitqCodeFq6, 256, 4096, true, {1, 8, 33}}, // small-M splits=8 on n<=8
        {GGML_FITQ2_FQ6,   kFitqCodeFq6, 384, 512, false, {1, 5, 35}}, // rot_out == 1 (output.weight)
    };

    uint32_t seed = 100u;
    for (const auto & tc : cases) {
        const auto * fmt = weight_format(tc.type);
        check(fmt != nullptr && fmt->has_a8(), "FITQ2 dense format registered with A8");
        check(fmt->max_exact_cols() == 8 && fmt->max_batch_cols() == 8, "FITQ2 max_exact/batch_cols == 8");
        const auto raw = make_v2_payload(tc.code, tc.rows, tc.cols, tc.rot_out, false, seed++);
        OwnedPool pool;
        const Mat m = fmt->load(raw, tc.rows, tc.cols, pool.uploader(), nullptr);

        // Verify workspace monotonicity over 1..64 and across kV2PrefillMaxCap = 512.
        size_t prev_ws = 0, prev_ws_sh = 0;
        for (int tok = 1; tok <= 64; ++tok) {
            const size_t ws = fmt->a8_workspace_bytes(m, tok, false);
            const size_t ws_sh = fmt->a8_workspace_bytes(m, tok, true);
            check(ws >= prev_ws && ws_sh >= prev_ws_sh, "workspace bytes must be monotonic");
            prev_ws = ws;
            prev_ws_sh = ws_sh;
        }
        for (int tok : {511, 512, 513, 1024}) {
            const size_t ws = fmt->a8_workspace_bytes(m, tok, false);
            const size_t ws_sh = fmt->a8_workspace_bytes(m, tok, true);
            check(ws >= prev_ws && ws_sh >= prev_ws_sh, "workspace bytes must be monotonic past 512");
            prev_ws = ws;
            prev_ws_sh = ws_sh;
        }

        // Verify dequant_h and register_host_dequant_rows via dequantize_host_rows on smaller shapes.
        if (size_t(tc.rows) * size_t(tc.cols) <= 1048576u) {
            std::vector<float> cpu_w(size_t(tc.rows) * size_t(tc.cols));
            dequantize_host_rows(tc.type, raw.data(), raw.size(), cpu_w.data(), tc.rows, tc.cols);
            DevBuf<__half> d_w(size_t(tc.rows) * size_t(tc.cols));
            fmt->dequant_h(m, d_w.p, nullptr);
            ck(cudaDeviceSynchronize());
            const auto gpu_h = d_w.get(size_t(tc.rows) * size_t(tc.cols));
            float max_dq = 0.0f;
            for (size_t i = 0; i < cpu_w.size(); ++i) {
                const float ref_h = __half2float(__float2half_rn(cpu_w[i]));
                max_dq = std::max(max_dq, std::fabs(__half2float(gpu_h[i]) - ref_h));
            }
            check(max_dq <= 2e-3f, "dequant_h mismatch: " + std::to_string(max_dq));
        }

        for (int n : tc.ns) {
            const auto x = make_inputs(tc.cols, n, seed++);
            std::vector<float> ref(size_t(n) * size_t(tc.rows));
            for (int t = 0; t < n; ++t) {
                fitq2_a8_block128_matvec(raw, x.data() + size_t(t) * size_t(tc.cols),
                                         ref.data() + size_t(t) * size_t(tc.rows), tc.rows, tc.cols);
            }
            DevBuf<float> d_x(x.size()), d_y(ref.size());
            d_x.put(x);
            const size_t ws_bytes = fmt->a8_workspace_bytes(m, n, false);
            DevBuf<char> d_ws(ws_bytes);
            fmt->project_a8(m, d_x.p, d_y.p, A8OutMode::F32, n, nullptr, d_ws.p, nullptr);
            ck(cudaDeviceSynchronize());
            const auto got = d_y.get(ref.size());
            const float diff = max_abs_diff(got, ref);
            check(diff <= 5e-4f, "dense F32 diff=" + std::to_string(diff) +
                                 " code=" + std::to_string(tc.code) + " n=" + std::to_string(n));

            // Check BF16, BF16AsF32, and F16FromBf16 output modes + unaligned out pointers for all modes.
            DevBuf<float> d_yf_ua(ref.size() + 1);
            fmt->project_a8(m, d_x.p, d_yf_ua.p + 1, A8OutMode::F32, n, nullptr, d_ws.p, nullptr);
            DevBuf<__nv_bfloat16> d_yb(ref.size()), d_yb_ua(ref.size() + 1);
            fmt->project_a8(m, d_x.p, d_yb.p, A8OutMode::BF16, n, nullptr, d_ws.p, nullptr);
            fmt->project_a8(m, d_x.p, d_yb_ua.p + 1, A8OutMode::BF16, n, nullptr, d_ws.p, nullptr);
            DevBuf<float> d_ybf(ref.size() + 1);
            fmt->project_a8(m, d_x.p, d_ybf.p + 1, A8OutMode::BF16AsF32, n, nullptr, d_ws.p, nullptr);
            DevBuf<__half> d_yh(ref.size()), d_yh_ua(ref.size() + 1);
            fmt->project_a8(m, d_x.p, d_yh.p, A8OutMode::F16FromBf16, n, nullptr, d_ws.p, nullptr);
            fmt->project_a8(m, d_x.p, d_yh_ua.p + 1, A8OutMode::F16FromBf16, n, nullptr, d_ws.p, nullptr);
            ck(cudaDeviceSynchronize());
            const auto got_f_ua = d_yf_ua.get(ref.size() + 1);
            const auto got_b = bf16_to_f32(d_yb.get(ref.size()));
            const auto got_b_ua = bf16_to_f32(d_yb_ua.get(ref.size() + 1));
            const auto got_bf_full = d_ybf.get(ref.size() + 1);
            const auto got_h = d_yh.get(ref.size());
            const auto got_h_ua = d_yh_ua.get(ref.size() + 1);
            for (size_t i = 0; i < ref.size(); ++i) {
                check(got[i] == got_f_ua[i + 1], "aligned vs unaligned F32 mismatch");
                check(got_b[i] == got_b_ua[i + 1], "aligned vs unaligned BF16 mismatch");
                check(got_b[i] == got_bf_full[i + 1], "BF16 vs unaligned BF16AsF32 mismatch");
                check(__half2float(got_h[i]) == __half2float(__float2half_rn(got_b[i])), "F16FromBf16 mismatch");
                check(__half2float(got_h[i]) == __half2float(got_h_ua[i + 1]), "aligned vs unaligned F16FromBf16 mismatch");
                check(std::fabs(got_b[i] - round_bf16(ref[i])) <= 0.05f, "dense BF16 diff");
            }
        }

        // Verify bitwise width invariance across n = 1 vs n = 8 (max_exact_cols()).
        {
            const int n = fmt->max_exact_cols();
            const auto x = make_inputs(tc.cols, n, seed++);
            DevBuf<float> d_x(x.size()), d_y8(size_t(n) * tc.rows), d_y1(size_t(tc.rows));
            d_x.put(x);
            fmt->project_a8(m, d_x.p, d_y8.p, A8OutMode::F32, n, nullptr);
            ck(cudaDeviceSynchronize());
            const auto y8 = d_y8.get(size_t(n) * tc.rows);
            for (int t = 0; t < n; ++t) {
                fmt->project_a8(m, d_x.p + size_t(t) * tc.cols, d_y1.p, A8OutMode::F32, 1, nullptr);
                ck(cudaDeviceSynchronize());
                const auto y1 = d_y1.get(size_t(tc.rows));
                check(std::memcmp(y1.data(), y8.data() + size_t(t) * tc.rows, size_t(tc.rows) * sizeof(float)) == 0,
                      "width invariance failed between n=1 and n=8");
            }
        }

        // Check FP16 matvec and matvec_f32 fallbacks.
        {
            const int n = 3;
            const auto x_f = make_inputs(tc.cols, n, seed++);
            std::vector<__half> x_h(x_f.size());
            std::vector<float> x_hf(x_f.size());
            for (size_t i = 0; i < x_f.size(); ++i) {
                x_h[i] = __float2half_rn(x_f[i]);
                x_hf[i] = __half2float(x_h[i]);
            }
            std::vector<float> ref(size_t(n) * size_t(tc.rows));
            for (int t = 0; t < n; ++t) {
                fitq2_a8_block128_matvec(raw, x_hf.data() + size_t(t) * size_t(tc.cols),
                                         ref.data() + size_t(t) * size_t(tc.rows), tc.rows, tc.cols);
            }
            DevBuf<__half> d_xh(x_h.size());
            DevBuf<float> d_yf(ref.size());
            DevBuf<__nv_bfloat16> d_yb(ref.size());
            d_xh.put(x_h);
            fmt->matvec_f32(m, d_xh.p, d_yf.p, n, nullptr);
            fmt->matvec(m, d_xh.p, d_yb.p, n, nullptr);
            ck(cudaDeviceSynchronize());
            const auto got_f = d_yf.get(ref.size());
            const auto got_b = bf16_to_f32(d_yb.get(ref.size()));
            check(max_abs_diff(got_f, ref) <= 5e-4f, "dense matvec_f32 diff");
            for (size_t i = 0; i < ref.size(); ++i) {
                check(got_b[i] == round_bf16(got_f[i]), "dense matvec BF16 mismatch vs matvec_f32");
            }
        }
    }
}

void test_shared_act_multichunk_and_cuda_graph() {
    std::printf("-- test_shared_act_multichunk_and_cuda_graph --\n");
    const int rows = 256, cols = 4096;
    const auto * fmt = weight_format(GGML_FITQ2_FQ5);
    std::vector<uint8_t> shared_signs(size_t(cols / 8), 0x5Au);
    const auto raw_a = make_v2_payload(5, rows, cols, true, false, 501u, &shared_signs);
    const auto raw_b = make_v2_payload(5, rows, cols, false, false, 502u, &shared_signs);

    const auto key_a = fmt->a8_input_key(raw_a.data(), raw_a.size());
    const auto key_b = fmt->a8_input_key(raw_b.data(), raw_b.size());
    check(!key_a.empty() && key_a == key_b, "shared FITQ2 a8_input_key must match");
    check((uint8_t(key_a[0]) & 0x80u) != 0u, "FITQ2 a8_input_key must carry v2 tag bit");

    OwnedPool pool;
    const Mat ma = fmt->load(raw_a, rows, cols, pool.uploader(), nullptr);
    const Mat mb = fmt->load(raw_b, rows, cols, pool.uploader(), nullptr);

    // Multi-chunk loop (> kV2PrefillMaxCap = 512, partial 1-token final chunk) with shared_act slicing +
    // CUDA graph capture with workspace == nullptr (proving zero allocation inside capture for fused32).
    {
        const int n_big = 513;
        const auto x = make_inputs(cols, n_big, 505u);
        DevBuf<float> d_x(x.size()), d_y0(size_t(n_big) * rows), d_y1(size_t(n_big) * rows);
        d_x.put(x);
        fmt->project_a8(ma, d_x.p, d_y0.p, A8OutMode::F32, n_big, nullptr);
        DevBuf<char> d_act(fmt->a8_act_bytes(cols, n_big));
        const A8Act sh = fmt->a8_act_view(d_act.p, cols, n_big);
        // Exercise a8_act_slice across two halves (256 + 257 = 513).
        fmt->act_a8(ma, d_x.p, 256, cols, sh, nullptr);
        fmt->act_a8(ma, d_x.p + size_t(256) * cols, n_big - 256, cols, fmt->a8_act_slice(sh, cols, 256), nullptr);
        ck(cudaDeviceSynchronize());
        check(v2_exact_workspace_bytes(rows, cols, n_big, true) == 0u, "fused32 shared_act needs zero workspace");

        cudaStream_t gstream = nullptr;
        ck(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        ck(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
        fmt->project_a8(ma, nullptr, d_y1.p, A8OutMode::F32, n_big, gstream, nullptr, &sh);
        ck(cudaStreamEndCapture(gstream, &gr));
        ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0));
        ck(cudaGraphLaunch(gx, gstream));
        ck(cudaStreamSynchronize(gstream));
        cudaGraphExecDestroy(gx);
        cudaGraphDestroy(gr);
        cudaStreamDestroy(gstream);
        check(d_y0.get(size_t(n_big) * rows) == d_y1.get(size_t(n_big) * rows),
              "multi-chunk n=513 graph fused32 shared_act mismatch");
    }

    // Capture shared act_a8 + two project_a8 calls in a CUDA graph reusing max_tokens=16 workspace for n=4.
    const int n = 4;
    const auto x = make_inputs(cols, n, 503u);
    DevBuf<float> d_x(x.size()), d_ya0(size_t(n) * rows), d_yb0(size_t(n) * rows);
    DevBuf<float> d_ya1(size_t(n) * rows), d_yb1(size_t(n) * rows);
    d_x.put(x);

    fmt->project_a8(ma, d_x.p, d_ya0.p, A8OutMode::F32, n, nullptr);
    fmt->project_a8(mb, d_x.p, d_yb0.p, A8OutMode::F32, n, nullptr);
    ck(cudaDeviceSynchronize());

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    DevBuf<char> d_act_buf(fmt->a8_act_bytes(cols, 16));
    const A8Act shared = fmt->a8_act_view(d_act_buf.p, cols, 16);
    const size_t ws_max = std::max(fmt->a8_workspace_bytes(ma, 16, true), fmt->a8_workspace_bytes(mb, 16, true));
    DevBuf<char> d_ws(ws_max);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    fmt->act_a8(ma, d_x.p, n, cols, shared, stream);
    fmt->project_a8(ma, nullptr, d_ya1.p, A8OutMode::F32, n, stream, d_ws.p, &shared);
    fmt->project_a8(mb, nullptr, d_yb1.p, A8OutMode::F32, n, stream, d_ws.p, &shared);
    ck(cudaStreamEndCapture(stream, &graph));
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    ck(cudaGraphLaunch(exec, stream));
    ck(cudaStreamSynchronize(stream));
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);

    check(d_ya0.get(size_t(n) * rows) == d_ya1.get(size_t(n) * rows), "graph shared act A bitwise mismatch");
    check(d_yb0.get(size_t(n) * rows) == d_yb1.get(size_t(n) * rows), "graph shared act B bitwise mismatch");
}

void test_routed_experts_all_modes() {
    std::printf("-- test_routed_experts_all_modes --\n");
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    check(efmt != nullptr && efmt->has_expert_a8() && efmt->has_load_into() && !efmt->has_expert_moe_a8_fused(),
          "FITQ2 experts capabilities");

    const int n_exp = 6;
    const int hidden = 512;
    const int ff = 256;
    std::vector<uint8_t> shared_in_signs(size_t(hidden / 8), 0xA3u);

    std::vector<std::vector<char>> ga_raw(n_exp), up_raw(n_exp), dn_raw(n_exp);
    for (int e = 0; e < n_exp; ++e) {
        ga_raw[e] = make_v2_payload(3, ff, hidden, e % 2 == 0, true, 600u + uint32_t(e), &shared_in_signs);
        up_raw[e] = make_v2_payload(3, ff, hidden, true, true, 700u + uint32_t(e), &shared_in_signs);
        dn_raw[e] = make_v2_payload(3, hidden, ff, true, true, 800u + uint32_t(e), nullptr);
    }

    size_t up_slot = 0, dn_slot = 0;
    check(efmt->expert_slot_layout(GGML_FITQ2_EXPS, ff, hidden, up_raw[0].size(), up_slot) && up_slot == up_raw[0].size(),
          "up expert_slot_layout");
    check(efmt->expert_slot_layout(GGML_FITQ2_EXPS, hidden, ff, dn_raw[0].size(), dn_slot) && dn_slot == dn_raw[0].size(),
          "dn expert_slot_layout");
    efmt->validate_expert_slot(up_raw[0].data(), up_raw[0].size(), ff, hidden);

    // Load banks via load_into() (aligned 16B staging) + verify direct load() on a single slot.
    OwnedPool pool;
    auto up_fn = pool.uploader();
    {
        const Mat single_loaded = efmt->load(up_raw[0], ff, hidden, up_fn, nullptr);
        check(single_loaded.p != nullptr && single_loaded.layout == up_slot, "direct expert load()");
    }
    const size_t ga_slot = ga_raw[0].size();
    check(ga_raw[1].size() <= ga_slot, "rot_out=1 slot fits in rot_out=128 slot");
    std::vector<char> ga_host(size_t(n_exp) * ga_slot, 0);
    std::vector<char> up_host(size_t(n_exp) * up_slot, 0);
    std::vector<char> dn_host(size_t(n_exp) * dn_slot, 0);
    for (int e = 0; e < n_exp; ++e) {
        Mat tmp{};
        // Use rot_out=128 for ga_raw[e] so all slots in ga_bank share exact ga_slot stride.
        ga_raw[e] = make_v2_payload(3, ff, hidden, true, true, 650u + uint32_t(e), &shared_in_signs);
        check(efmt->load_into(ga_raw[e].data(), ga_raw[e].size(), ff, hidden,
                              ga_host.data() + size_t(e) * ga_slot, ga_slot, nullptr, 0, tmp),
              "ga load_into");
        check(efmt->load_into(up_raw[e].data(), up_raw[e].size(), ff, hidden,
                              up_host.data() + size_t(e) * up_slot, up_slot, nullptr, 0, tmp),
              "up load_into");
        check(efmt->load_into(dn_raw[e].data(), dn_raw[e].size(), hidden, ff,
                              dn_host.data() + size_t(e) * dn_slot, dn_slot, nullptr, 0, tmp),
              "dn load_into");
    }
    const Mat ga_bank{up_fn(ga_host.data(), ga_host.size()), GGML_FITQ2_EXPS, ff * n_exp, hidden, nullptr, efmt, nullptr, uint32_t(ga_slot)};
    const Mat up_bank{up_fn(up_host.data(), up_host.size()), GGML_FITQ2_EXPS, ff * n_exp, hidden, nullptr, efmt, nullptr, uint32_t(up_slot)};
    const Mat dn_bank{up_fn(dn_host.data(), dn_host.size()), GGML_FITQ2_EXPS, hidden * n_exp, ff, nullptr, efmt, nullptr, uint32_t(dn_slot)};

    // Verify load_a8_input() both standalone and from_slot!
    std::vector<char> desc(sizeof(FitqSlot) + shared_in_signs.size(), 0);
    FitqSlot sh{};
    sh.cols = uint32_t(hidden);
    sh.rot_in_log2 = 7;
    sh.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign);
    sh.sign_bytes = uint32_t(shared_in_signs.size());
    std::memcpy(desc.data(), &sh, sizeof sh);
    std::memcpy(desc.data() + sizeof sh, shared_in_signs.data(), shared_in_signs.size());
    const Mat shared_desc = efmt->load_a8_input(desc, hidden, up_fn, nullptr);
    const Mat shared_from_slot = efmt->load_a8_input(up_raw[0], hidden, up_fn, nullptr);
    check(shared_from_slot.meta != nullptr && shared_from_slot.cols == hidden, "load_a8_input from_slot");

    // 1. Flat decode + Dedup decode (including trailing slot == -1, dedup_groups == 0 fallback, paired (g,u), single-g, CUDA graph).
    {
        const int tokens = 4, topk = 2, a = tokens * topk;
        const std::vector<int> slots = {0, 2, 2, -1, 0, 5, 0, 2};
        const auto x_f = make_inputs(hidden, tokens, 901u);

        std::vector<float> ref_ga(size_t(a) * size_t(ff), -99.0f);
        std::vector<float> ref_up(size_t(a) * size_t(ff), -99.0f);
        std::vector<__half> dn_in_h(size_t(a) * size_t(ff), __float2half_rn(0.0f));
        std::vector<float> ref_dn(size_t(a) * size_t(hidden), -99.0f);
        for (int idx = 0; idx < a; ++idx) {
            const int s = slots[idx];
            if (s < 0) continue;
            const int tok = idx / topk;
            fitq2_a8_block128_matvec(ga_raw[s], x_f.data() + size_t(tok) * hidden,
                                     ref_ga.data() + size_t(idx) * ff, ff, hidden);
            fitq2_a8_block128_matvec(up_raw[s], x_f.data() + size_t(tok) * hidden,
                                     ref_up.data() + size_t(idx) * ff, ff, hidden);
            std::vector<float> act_f(ff);
            for (int r = 0; r < ff; ++r) {
                const float v = std::max(0.0f, ref_up[size_t(idx) * ff + r]);
                const __half h = __float2half_rn(v * v);
                dn_in_h[size_t(idx) * ff + r] = h;
                act_f[r] = __half2float(h);
            }
            fitq2_a8_block128_matvec(dn_raw[s], act_f.data(), ref_dn.data() + size_t(idx) * hidden, hidden, ff);
        }

        DevBuf<float> d_x(x_f.size()), d_ga_flat(ref_ga.size()), d_up_flat(ref_up.size());
        DevBuf<float> d_ga_dedup(ref_ga.size()), d_up_dedup(ref_up.size());
        DevBuf<float> d_dn_flat(ref_dn.size()), d_dn_dedup(ref_dn.size());
        DevBuf<__half> d_dn_in(dn_in_h.size());
        DevBuf<int> d_slots(slots.size());
        d_x.put(x_f);
        d_dn_in.put(dn_in_h);
        d_slots.put(slots);

        DevBuf<char> d_shared_buf(efmt->a8_act_bytes(hidden, tokens));
        const A8Act shared = efmt->a8_act_view(d_shared_buf.p, hidden, tokens);
        efmt->act_a8(shared_desc, d_x.p, tokens, hidden, shared, nullptr);

        // Paired (g, u) flat decode + single-g + single-u + dedup_groups == 0 fallback!
        A8ExpertRoutes r_flat{d_slots.p, nullptr, nullptr, tokens, topk};
        DevBuf<char> d_pair_ex(efmt->expert_a8_extra_bytes(ff, hidden, r_flat, true));
        efmt->expert_gateup_a8(ga_bank, up_bank, ff, nullptr, r_flat, {d_ga_flat.p}, {d_up_flat.p}, false, nullptr,
                               nullptr, shared, d_pair_ex.p);

        DevBuf<char> d_dn_ws(efmt->expert_a8_act_bytes(ff, a, false));
        DevBuf<char> d_dn_ex(efmt->expert_a8_extra_bytes(hidden, ff, r_flat, false));
        A8ExpertRoutes r_dedup0{d_slots.p, nullptr, nullptr, tokens, topk, 0, 0, d_slots.p, 0};
        efmt->expert_down_a8(dn_bank, hidden, d_dn_in.p, r_dedup0, {d_dn_flat.p}, false, nullptr, d_dn_ws.p, d_dn_ex.p);

        // Drain stream 0 before launching non-blocking graph stream on shared scratch!
        ck(cudaDeviceSynchronize());

        // Dedup map with trailing slot == -1 entry (as emitted by moe_dedup_maps).
        constexpr int kDS = tqllm_cuda::kDedupStride;
        constexpr int kDC = tqllm_cuda::kDedupCols;
        std::vector<int> dmap;
        for (int s : {0, 2, 5, -1}) {
            std::vector<int> entry(kDS, 0);
            entry[0] = s;
            int cnt = 0;
            if (s >= 0) {
                for (int idx = 0; idx < a; ++idx) {
                    if (slots[idx] == s) {
                        entry[2 + cnt] = idx / topk;
                        entry[2 + kDC + cnt] = idx;
                        ++cnt;
                    }
                }
            }
            entry[1] = cnt;
            dmap.insert(dmap.end(), entry.begin(), entry.end());
        }
        DevBuf<int> d_dmap(dmap.size());
        d_dmap.put(dmap);
        A8ExpertRoutes r_dedup{d_slots.p, nullptr, nullptr, tokens, topk, 0, 0, d_dmap.p, 4};

        // Capture paired (g, u) + down dedup decode in a CUDA graph!
        cudaStream_t st = nullptr;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        efmt->act_a8(shared_desc, d_x.p, tokens, hidden, shared, st);
        efmt->expert_gateup_a8(ga_bank, up_bank, ff, nullptr, r_dedup, {d_ga_dedup.p}, {d_up_dedup.p}, false, st,
                               nullptr, shared, d_pair_ex.p);
        efmt->expert_down_a8(dn_bank, hidden, d_dn_in.p, r_dedup, {d_dn_dedup.p}, false, st, d_dn_ws.p, d_dn_ex.p);
        ck(cudaStreamEndCapture(st, &gr));
        ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        ck(cudaGraphLaunch(ex, st));
        ck(cudaStreamSynchronize(st));
        cudaGraphExecDestroy(ex);
        cudaGraphDestroy(gr);
        cudaStreamDestroy(st);

        const auto ga_f = d_ga_flat.get(ref_ga.size());
        const auto ga_d = d_ga_dedup.get(ref_ga.size());
        const auto up_f = d_up_flat.get(ref_up.size());
        const auto up_d = d_up_dedup.get(ref_up.size());
        const auto dn_f = d_dn_flat.get(ref_dn.size());
        const auto dn_d = d_dn_dedup.get(ref_dn.size());
        for (int idx = 0; idx < a; ++idx) {
            if (slots[idx] < 0) continue;
            for (int r = 0; r < ff; ++r) {
                const size_t o = size_t(idx) * ff + r;
                check(std::fabs(ga_f[o] - ref_ga[o]) <= 5e-4f, "ga flat diff");
                check(std::fabs(ga_d[o] - ref_ga[o]) <= 5e-4f, "ga dedup diff");
                check(std::fabs(up_f[o] - ref_up[o]) <= 5e-4f, "up flat diff");
                check(std::fabs(up_d[o] - ref_up[o]) <= 5e-4f, "up dedup diff");
            }
            for (int r = 0; r < hidden; ++r) {
                const size_t o = size_t(idx) * hidden + r;
                check(std::fabs(dn_f[o] - ref_dn[o]) <= 5e-4f, "dn flat diff");
                check(std::fabs(dn_d[o] - ref_dn[o]) <= 5e-4f, "dn dedup diff");
            }
        }

        // Check FP16 expert_matvec (both per_assignment=false and true).
        std::vector<__half> x_h(x_f.size());
        for (size_t i = 0; i < x_f.size(); ++i) x_h[i] = __float2half_rn(x_f[i]);
        DevBuf<__half> d_xh(x_h.size());
        d_xh.put(x_h);
        DevBuf<__nv_bfloat16> d_up_h(size_t(a) * ff), d_dn_h(size_t(a) * hidden);
        efmt->expert_matvec(up_bank, d_xh.p, d_up_h.p, ff, d_slots.p, tokens, topk, false, nullptr);
        efmt->expert_matvec(dn_bank, d_dn_in.p, d_dn_h.p, hidden, d_slots.p, tokens, topk, true, nullptr);
        ck(cudaDeviceSynchronize());
        const auto dn_hb = bf16_to_f32(d_dn_h.get(size_t(a) * hidden));
        for (int idx = 0; idx < a; ++idx) {
            if (slots[idx] < 0) continue;
            for (int r = 0; r < hidden; ++r) {
                const size_t o = size_t(idx) * hidden + r;
                check(std::fabs(dn_hb[o] - round_bf16(ref_dn[o])) <= 0.05f, "expert_matvec dn mismatch");
            }
        }
    }

    // 2. Split-K dedup (cols=1024, rows=128, a=4 -> splits=2, paired (g, u), with trailing slot == -1 & rot_out=1).
    {
        const int r2 = 128, c2 = 1024;
        const auto raw0 = make_v2_payload(5, r2, c2, false, true, 950u);
        const auto raw1 = make_v2_payload(kFitqCodeFq6, r2, c2, false, true, 951u);
        // Make uniform slot size >= max(raw0, raw1) by testing same code (fq5) in a bank.
        const auto raw1_5 = make_v2_payload(5, r2, c2, false, true, 953u);
        std::vector<char> bank_h(raw0.size() * 2);
        std::memcpy(bank_h.data(), raw0.data(), raw0.size());
        std::memcpy(bank_h.data() + raw0.size(), raw1_5.data(), raw1_5.size());
        const Mat bank2{up_fn(bank_h.data(), bank_h.size()), GGML_FITQ2_EXPS, r2 * 2, c2, nullptr, efmt, nullptr, uint32_t(raw0.size())};
        const int tokens = 2, topk = 2, a = 4;
        const std::vector<int> slots = {0, 1, 0, 1};
        const auto x_f = make_inputs(c2, tokens, 952u);
        constexpr int kDS = tqllm_cuda::kDedupStride;
        constexpr int kDC = tqllm_cuda::kDedupCols;
        std::vector<int> dmap(3 * kDS, 0);
        dmap[0] = 0; dmap[1] = 2; dmap[2] = 0; dmap[3] = 1; dmap[2 + kDC] = 0; dmap[2 + kDC + 1] = 2;
        dmap[kDS + 0] = 1; dmap[kDS + 1] = 2; dmap[kDS + 2] = 0; dmap[kDS + 3] = 1; dmap[kDS + 2 + kDC] = 1; dmap[kDS + 2 + kDC + 1] = 3;
        dmap[2 * kDS + 0] = -1;
        DevBuf<float> d_x(x_f.size()), d_yg(size_t(a) * r2), d_yu(size_t(a) * r2);
        DevBuf<int> d_slots(slots.size()), d_dmap(dmap.size());
        d_x.put(x_f); d_slots.put(slots); d_dmap.put(dmap);
        A8ExpertRoutes r_sp{d_slots.p, nullptr, nullptr, tokens, topk, 0, 0, d_dmap.p, 3};
        // Check extra_bytes monotonicity across splits=2 -> splits=1 transitions.
        size_t prev_ex = 0;
        for (int tok = 1; tok <= 64; ++tok) {
            A8ExpertRoutes rt{d_slots.p, nullptr, nullptr, tok, topk};
            const size_t ex = efmt->expert_a8_extra_bytes(r2, c2, rt, true);
            check(ex >= prev_ex, "expert_a8_extra_bytes must be monotonic");
            prev_ex = ex;
        }
        efmt->expert_gateup_a8(bank2, bank2, r2, d_x.p, r_sp, {d_yg.p}, {d_yu.p}, false, nullptr);
        ck(cudaDeviceSynchronize());
        const auto got_g = d_yg.get(size_t(a) * r2);
        const auto got_u = d_yu.get(size_t(a) * r2);
        for (int idx = 0; idx < a; ++idx) {
            std::vector<float> ref(r2);
            fitq2_a8_block128_matvec(slots[idx] ? raw1_5 : raw0, x_f.data() + size_t(idx / topk) * c2, ref.data(), r2, c2);
            for (int r = 0; r < r2; ++r) {
                check(std::fabs(got_g[size_t(idx) * r2 + r] - ref[r]) <= 5e-4f, "split-K dedup g mismatch");
                check(std::fabs(got_u[size_t(idx) * r2 + r] - ref[r]) <= 5e-4f, "split-K dedup u mismatch");
            }
        }
        (void)raw1;
    }

    // 3. Grouped prefill: multi-tile > 32, empty slot, paired unshared (shared={}), shared single-u, and expert_gemm.
    {
        const int tokens = 48, topk = 2, a = tokens * topk;
        const auto x_f = make_inputs(hidden, tokens, 970u);
        const int list_stride = a;
        std::vector<int> counts(n_exp, 0);
        std::vector<int> assigns(size_t(n_exp) * size_t(list_stride), 0);
        std::vector<int> slot_of(a, 0);
        for (int t = 0; t < tokens; ++t) {
            const int s0 = (t < 40) ? 0 : 1;
            const int s1 = (t % 3 == 0) ? 2 : (t % 3 == 1 ? 3 : 5);
            const int a0 = t * topk, a1 = t * topk + 1;
            slot_of[a0] = s0; slot_of[a1] = s1;
            assigns[size_t(s0) * list_stride + counts[s0]++] = a0;
            assigns[size_t(s1) * list_stride + counts[s1]++] = a1;
        }

        DevBuf<float> d_x(x_f.size()), d_ga(size_t(a) * ff), d_up(size_t(a) * ff);
        DevBuf<float> d_up_hc(size_t(a) * ff), d_up_rmap(size_t(a) * ff);
        DevBuf<__nv_bfloat16> d_dn(size_t(a) * hidden), d_dn_gemm(size_t(a) * hidden), d_dn_hc(size_t(a) * hidden);
        DevBuf<int> d_counts(counts.size()), d_assigns(assigns.size());
        d_x.put(x_f); d_counts.put(counts); d_assigns.put(assigns);

        A8ExpertRoutes r_grp{nullptr, d_counts.p, d_assigns.p, tokens, topk, n_exp, list_stride};
        // Unshared paired grouped prefill (exercises fitq2_expert_act_k via active_assigns + proj=1)!
        efmt->expert_gateup_a8(ga_bank, up_bank, ff, d_x.p, r_grp, {d_ga.p}, {d_up.p}, false, nullptr);

        // Exact host_counts + shared_row_map (exercises Pass B shared A8 indirect token map & zero-count no-op)!
        DevBuf<char> d_sh_grp(efmt->a8_act_bytes(hidden, tokens));
        const A8Act sh_grp = efmt->a8_act_view(d_sh_grp.p, hidden, tokens);
        efmt->act_a8(shared_desc, d_x.p, tokens, hidden, sh_grp, nullptr);
        A8ExpertRoutes r_grp_hc = r_grp;
        r_grp_hc.host_counts = counts.data();
        efmt->expert_gateup_a8({}, up_bank, ff, nullptr, r_grp_hc, {}, {d_up_hc.p}, false, nullptr, nullptr, sh_grp);

        std::vector<int> compact_assigns(size_t(n_exp) * size_t(list_stride), 0);
        std::vector<int> row_map(size_t(a), 0);
        std::vector<int> compact_to_orig(size_t(a), 0);
        int comp_pos = 0;
        for (int s = 0; s < n_exp; ++s) {
            for (int i = 0; i < counts[s]; ++i) {
                const int orig_a = assigns[size_t(s) * list_stride + i];
                const int r = comp_pos++;
                compact_assigns[size_t(s) * list_stride + i] = r;
                row_map[r] = orig_a / topk;
                compact_to_orig[r] = orig_a;
            }
        }
        DevBuf<int> d_cassigns(compact_assigns.size()), d_rmap(row_map.size());
        d_cassigns.put(compact_assigns);
        d_rmap.put(row_map);
        A8ExpertRoutes r_rmap{nullptr, d_counts.p, d_cassigns.p, a, 1, n_exp, list_stride,
                              nullptr, 0, counts.data(), d_rmap.p};
        efmt->expert_gateup_a8({}, up_bank, ff, nullptr, r_rmap, {}, {d_up_rmap.p}, false, nullptr, nullptr, sh_grp);
        // Zero host_counts must no-op cleanly without overwriting a distinct sentinel output buffer.
        std::vector<int> zero_counts(n_exp, 0);
        DevBuf<float> d_sentinel(size_t(a) * ff);
        const std::vector<float> sentinel_h(size_t(a) * ff, -77.0f);
        d_sentinel.put(sentinel_h);
        A8ExpertRoutes r_zero = r_rmap;
        r_zero.host_counts = zero_counts.data();
        check(efmt->expert_a8_extra_bytes(ff, hidden, r_zero, false) == 0u, "zero host_counts extra_bytes == 0");
        efmt->expert_gateup_a8({}, up_bank, ff, nullptr, r_zero, {}, {d_sentinel.p}, false, nullptr, nullptr, sh_grp);

        ck(cudaDeviceSynchronize());
        check(d_sentinel.get(size_t(a) * ff) == sentinel_h, "zero host_counts must not modify output buffer");
        const auto got_ga = d_ga.get(size_t(a) * ff);
        const auto got_up = d_up.get(size_t(a) * ff);
        const auto got_up_hc = d_up_hc.get(size_t(a) * ff);
        const auto got_up_rmap = d_up_rmap.get(size_t(a) * ff);
        check(got_up == got_up_hc, "grouped host_counts shared up bitwise mismatch");
        for (int r = 0; r < a; ++r) {
            const int orig_a = compact_to_orig[r];
            check(std::memcmp(got_up_rmap.data() + size_t(r) * ff,
                              got_up.data() + size_t(orig_a) * ff, size_t(ff) * sizeof(float)) == 0,
                  "grouped shared_row_map up bitwise mismatch");
        }

        std::vector<__half> dn_in_h(size_t(a) * ff);
        for (size_t i = 0; i < got_up.size(); ++i) dn_in_h[i] = __float2half_rn(got_up[i]);
        DevBuf<__half> d_dn_in(dn_in_h.size());
        d_dn_in.put(dn_in_h);
        efmt->expert_down_a8(dn_bank, hidden, d_dn_in.p, r_grp, {d_dn.p}, true, nullptr);
        efmt->expert_down_a8(dn_bank, hidden, d_dn_in.p, r_grp_hc, {d_dn_hc.p}, true, nullptr);
        check(efmt->expert_gemm(dn_bank, d_dn_in.p, d_dn_gemm.p, hidden, d_counts.p, d_assigns.p,
                                list_stride, n_exp, topk, true, nullptr),
              "expert_gemm returned true");
        check(efmt->expert_gemm(dn_bank, d_dn_in.p, d_dn_gemm.p, hidden, d_counts.p, d_assigns.p,
                                0, n_exp, topk, true, nullptr),
              "expert_gemm zero capacity");
        ck(cudaDeviceSynchronize());
        const auto got_dn = bf16_to_f32(d_dn.get(size_t(a) * hidden));
        const auto got_dn_g = bf16_to_f32(d_dn_gemm.get(size_t(a) * hidden));
        const auto got_dn_hc = bf16_to_f32(d_dn_hc.get(size_t(a) * hidden));
        check(got_dn == got_dn_hc, "grouped host_counts down bitwise mismatch");

        for (int idx = 0; idx < a; ++idx) {
            const int s = slot_of[idx];
            std::vector<float> ref_g(ff), ref_u(ff);
            fitq2_a8_block128_matvec(ga_raw[s], x_f.data() + size_t(idx / topk) * hidden, ref_g.data(), ff, hidden);
            fitq2_a8_block128_matvec(up_raw[s], x_f.data() + size_t(idx / topk) * hidden, ref_u.data(), ff, hidden);
            for (int r = 0; r < ff; ++r) {
                check(std::fabs(got_ga[size_t(idx) * ff + r] - ref_g[r]) <= 5e-4f, "grouped prefill ga mismatch");
                check(std::fabs(got_up[size_t(idx) * ff + r] - ref_u[r]) <= 5e-4f, "grouped prefill up mismatch");
            }
            std::vector<float> in_f(ff), ref_d(hidden);
            for (int r = 0; r < ff; ++r) in_f[r] = __half2float(dn_in_h[size_t(idx) * ff + r]);
            fitq2_a8_block128_matvec(dn_raw[s], in_f.data(), ref_d.data(), hidden, ff);
            for (int r = 0; r < hidden; ++r) {
                const size_t o = size_t(idx) * hidden + r;
                check(std::fabs(got_dn[o] - round_bf16(ref_d[r])) <= 0.05f, "grouped prefill dn mismatch");
                check(got_dn[o] == got_dn_g[o], "expert_gemm vs expert_down_a8 mismatch");
            }
        }
    }

    // 4. Grouped prefill edge cases: fq5 & fq6, rot_out=false, odd tail counts {1, 7, 9, 17, 31, 33},
    //    paired (g, u) + bf16 + explicit extra_workspace + shared_row_map into W > a_batch, negative host_counts clamp.
    for (uint8_t code : {uint8_t(5), uint8_t(kFitqCodeFq6)}) {
        const bool rot_out = (code == 5);
        const int slots = 6;
        const int slot_counts[slots] = {1, 7, 9, 17, 31, 33};
        const int a_batch = 1 + 7 + 9 + 17 + 31 + 33;  // 98
        const int W = 130;  // strictly > a_batch
        const int list_stride = 40;
        std::vector<uint8_t> signs(size_t(hidden / 8), code == 5 ? 0x3Cu : 0xA5u);
        std::vector<std::vector<char>> g_raw(slots), u_raw(slots);
        std::vector<char> g_cat, u_cat;
        size_t sb_g = 0, sb_u = 0;
        for (int s = 0; s < slots; ++s) {
            g_raw[s] = make_v2_payload(code, ff, hidden, rot_out, true, 1200u + uint32_t(code * 32 + s * 2), &signs);
            u_raw[s] = make_v2_payload(code, ff, hidden, !rot_out, true, 1200u + uint32_t(code * 32 + s * 2 + 1), &signs);
            sb_g = g_raw[s].size();
            sb_u = u_raw[s].size();
            g_cat.insert(g_cat.end(), g_raw[s].begin(), g_raw[s].end());
            u_cat.insert(u_cat.end(), u_raw[s].begin(), u_raw[s].end());
        }
        const Mat gb{pool.uploader()(g_cat.data(), g_cat.size()), GGML_FITQ2_EXPS, ff * slots, hidden, nullptr, efmt, nullptr, uint32_t(sb_g)};
        const Mat ub{pool.uploader()(u_cat.data(), u_cat.size()), GGML_FITQ2_EXPS, ff * slots, hidden, nullptr, efmt, nullptr, uint32_t(sb_u)};
        const Mat sd = efmt->load_a8_input(g_raw[0], hidden, pool.uploader(), nullptr);

        const auto x_w = make_inputs(hidden, W, 1300u + code);
        DevBuf<float> d_xw(x_w.size());
        d_xw.put(x_w);
        DevBuf<char> d_sh(efmt->a8_act_bytes(hidden, W));
        const A8Act sh_w = efmt->a8_act_view(d_sh.p, hidden, W);
        efmt->act_a8(sd, d_xw.p, 64, hidden, sh_w, nullptr);
        efmt->act_a8(sd, d_xw.p + size_t(64) * hidden, W - 64, hidden, efmt->a8_act_slice(sh_w, hidden, 64), nullptr);

        std::vector<int> counts(slot_counts, slot_counts + slots);
        std::vector<int> assigns(size_t(slots) * list_stride, 0);
        std::vector<int> rmap(size_t(a_batch), 0), slot_of_a(size_t(a_batch), 0);
        int pos_a = 0;
        for (int s = 0; s < slots; ++s) {
            for (int i = 0; i < counts[s]; ++i) {
                assigns[size_t(s) * list_stride + i] = pos_a;
                rmap[pos_a] = (W - 1) - pos_a;  // maps into upper W indices >= a_batch too
                slot_of_a[pos_a] = s;
                ++pos_a;
            }
        }
        DevBuf<int> d_cnt(slots), d_asg(assigns.size()), d_rmap(a_batch);
        d_cnt.put(counts); d_asg.put(assigns); d_rmap.put(rmap);
        DevBuf<__nv_bfloat16> d_og(size_t(a_batch) * ff), d_ou(size_t(a_batch) * ff);
        A8ExpertRoutes r_pair{nullptr, d_cnt.p, d_asg.p, a_batch, 1, slots, list_stride,
                              nullptr, 0, counts.data(), d_rmap.p};
        const size_t ex_b = efmt->expert_a8_extra_bytes(ff, hidden, r_pair, true);
        DevBuf<char> d_ex(ex_b);
        efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_pair, {d_og.p}, {d_ou.p}, /*bf16=*/true, nullptr,
                               nullptr, sh_w, d_ex.p);
        ck(cudaDeviceSynchronize());
        const auto got_g = bf16_to_f32(d_og.get(size_t(a_batch) * ff));
        const auto got_u = bf16_to_f32(d_ou.get(size_t(a_batch) * ff));
        for (int idx = 0; idx < a_batch; ++idx) {
            const int s = slot_of_a[idx], tok = rmap[idx];
            std::vector<float> rg(ff), ru(ff);
            fitq2_a8_block128_matvec(g_raw[s], x_w.data() + size_t(tok) * hidden, rg.data(), ff, hidden);
            fitq2_a8_block128_matvec(u_raw[s], x_w.data() + size_t(tok) * hidden, ru.data(), ff, hidden);
            for (int r = 0; r < ff; ++r) {
                check(std::fabs(got_g[size_t(idx) * ff + r] - round_bf16(rg[r])) <= 0.05f, "grouped odd-tail fq5/fq6 g mismatch");
                check(std::fabs(got_u[size_t(idx) * ff + r] - round_bf16(ru[r])) <= 0.05f, "grouped odd-tail fq5/fq6 u mismatch");
            }
        }
        // Negative host_counts entry clamps to 0 without throwing.
        int neg_hc[slots] = {-5, 0, 0, 0, 0, 0};
        A8ExpertRoutes r_neg = r_pair;
        r_neg.host_counts = neg_hc;
        check(efmt->expert_a8_extra_bytes(ff, hidden, r_neg, true) == 0u, "negative host_counts clamps to 0");
    }
}

void test_wide128_dense_and_grouped_parity() {
    std::printf("-- test_wide128_dense_and_grouped_parity --\n");

    // 0. Pure dispatch boundary tests (sm_80+ gate, dense tokens >= 64, grouped avg per 128-tile >= 48).
    check(!v2_use_dense_wide128(63, true), "dense wide128 boundary 63 -> false");
    check(v2_use_dense_wide128(64, true), "dense wide128 boundary 64 -> true");
    check(!v2_use_dense_wide128(128, false), "dense wide128 requires Ampere+ MMA");
    check(!v2_use_grouped_wide128(47, 1, true), "grouped wide128 boundary 47/1 -> false");
    check(v2_use_grouped_wide128(48, 1, true), "grouped wide128 boundary 48/1 -> true");
    // Skewed batch: 1 hot slot (c=480 -> 4 tiles) + 9 cold slots (c=1 -> 9 tiles) = 489 across 13 tiles (37.6/tile < 48).
    check(!v2_use_grouped_wide128(489, 13, true), "grouped wide128 skewed tile average < 48 -> false");
    check(!v2_use_grouped_wide128(0, 0, true), "grouped wide128 zero tiles -> false");
    check(!v2_use_grouped_wide128(128, 1, false), "grouped wide128 requires Ampere+ MMA");

    OwnedPool pool;
    auto up = pool.uploader();

    // 1. Dense 128-col fused kernel (tokens >= 64): bit-exact vs 32-col slices across all 3 codes,
    //    d_cols = 1024 (nb = 8), rot_out = false/true, all 4 A8OutModes (aligned & unaligned +1 elem),
    //    partial/odd epilogue tails {64, 65, 97, 127, 128, 129, 193}, non-16B act.q fallback, and CUDA graph.
    const int d_rows = 256, d_cols = 1024;
    const struct { GgmlType type; uint8_t code; bool rot_out; } d_cases[] = {
        {GGML_FITQ2_FQ3P5, 3, true},
        {GGML_FITQ2_FQ5,   5, false},
        {GGML_FITQ2_FQ6,   kFitqCodeFq6, true},
    };
    for (const auto & dc : d_cases) {
        const auto * fmt = weight_format(dc.type);
        const auto raw = make_v2_payload(dc.code, d_rows, d_cols, dc.rot_out, false, 3000u + dc.code);
        const Mat m = fmt->load(raw, d_rows, d_cols, up, nullptr);
        for (int n : {64, 65, 97, 127, 128, 129, 193}) {
            const auto x = make_inputs(d_cols, n, 3100u + uint32_t(dc.code * 32 + n));
            DevBuf<float> dx(x.size()), dy_wide(size_t(n) * d_rows), dy_ref(size_t(n) * d_rows);
            dx.put(x);
            DevBuf<char> dact(fmt->a8_act_bytes(d_cols, n));
            const A8Act sh = fmt->a8_act_view(dact.p, d_cols, n);
            fmt->act_a8(m, dx.p, n, d_cols, sh, nullptr);

            // Reference: chunk into slices strictly in [32, 63] so every row runs fitq2_mma32_fused_k.
            for (int off = 0; off < n;) {
                const int nw = (n - off <= 63) ? (n - off) : 32;
                const A8Act sub = fmt->a8_act_slice(sh, d_cols, off);
                fmt->project_a8(m, nullptr, dy_ref.p + size_t(off) * d_rows, A8OutMode::F32, nw, nullptr, nullptr, &sub);
                off += nw;
            }
            fmt->project_a8(m, nullptr, dy_wide.p, A8OutMode::F32, n, nullptr, nullptr, &sh);
            ck(cudaDeviceSynchronize());
            const auto got_w = dy_wide.get(size_t(n) * d_rows);
            const auto got_r = dy_ref.get(size_t(n) * d_rows);
            check(got_w == got_r, "wide128 dense F32 bitwise mismatch vs 32-col");

            if (n == 129) {
                // All 4 A8OutModes (both aligned and +1-element unaligned) + non-16B act.q (+4 B offset).
                const size_t elems = size_t(n) * d_rows;
                DevBuf<float> dy_bf_w(elems), dy_bf_r(elems), dy_f32_un(elems + 1), dy_bf_un(elems + 1);
                DevBuf<__half> dy_h_w(elems), dy_h_r(elems), dy_h_un(elems + 1);
                DevBuf<__nv_bfloat16> dy_b_w(elems), dy_b_r(elems), dy_b_un(elems + 1);
                for (int off = 0; off < n;) {
                    const int nw = (n - off <= 63) ? (n - off) : 32;
                    const A8Act sub = fmt->a8_act_slice(sh, d_cols, off);
                    fmt->project_a8(m, nullptr, dy_bf_r.p + size_t(off) * d_rows, A8OutMode::BF16AsF32, nw, nullptr, nullptr, &sub);
                    fmt->project_a8(m, nullptr, dy_h_r.p + size_t(off) * d_rows, A8OutMode::F16FromBf16, nw, nullptr, nullptr, &sub);
                    fmt->project_a8(m, nullptr, dy_b_r.p + size_t(off) * d_rows, A8OutMode::BF16, nw, nullptr, nullptr, &sub);
                    off += nw;
                }
                fmt->project_a8(m, nullptr, dy_bf_w.p, A8OutMode::BF16AsF32, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_h_w.p, A8OutMode::F16FromBf16, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_b_w.p, A8OutMode::BF16, n, nullptr, nullptr, &sh);

                // +1 element offset forces scalar store_out fallback in v2_store_dense_out4 for every mode.
                fmt->project_a8(m, nullptr, dy_f32_un.p + 1, A8OutMode::F32, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_bf_un.p + 1, A8OutMode::BF16AsF32, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_h_un.p + 1, A8OutMode::F16FromBf16, n, nullptr, nullptr, &sh);
                fmt->project_a8(m, nullptr, dy_b_un.p + 1, A8OutMode::BF16, n, nullptr, nullptr, &sh);

                // Misaligned act.q (+4 B -> 4B-aligned, non-16B-aligned) exercises the non-cp.async scalar branch.
                DevBuf<char> dact_u(fmt->a8_act_bytes(d_cols, n) + 16);
                const A8Act sh_u = fmt->a8_act_view(dact_u.p + 4, d_cols, n);
                fmt->act_a8(m, dx.p, n, d_cols, sh_u, nullptr);
                DevBuf<float> dy_u(elems);
                fmt->project_a8(m, nullptr, dy_u.p, A8OutMode::F32, n, nullptr, nullptr, &sh_u);

                ck(cudaDeviceSynchronize());
                const auto bfr = dy_bf_r.get(elems);
                const auto hw = dy_h_w.get(elems), hr = dy_h_r.get(elems);
                const auto bw = dy_b_w.get(elems), br = dy_b_r.get(elems);
                check(dy_bf_w.get(elems) == bfr, "wide128 dense BF16AsF32 mismatch");
                check(std::memcmp(hw.data(), hr.data(), elems * sizeof(__half)) == 0, "wide128 dense F16FromBf16 mismatch");
                check(std::memcmp(bw.data(), br.data(), elems * sizeof(__nv_bfloat16)) == 0, "wide128 dense BF16 mismatch");
                check(dy_u.get(elems) == got_r, "wide128 dense non-16B act.q fallback mismatch");

                const auto f32_un = dy_f32_un.get(elems + 1);
                const auto bf_un = dy_bf_un.get(elems + 1);
                const auto h_un = dy_h_un.get(elems + 1);
                const auto b_un = dy_b_un.get(elems + 1);
                check(std::memcmp(f32_un.data() + 1, got_r.data(), elems * sizeof(float)) == 0, "wide128 dense unaligned F32 mismatch");
                check(std::memcmp(bf_un.data() + 1, bfr.data(), elems * sizeof(float)) == 0, "wide128 dense unaligned BF16AsF32 mismatch");
                check(std::memcmp(h_un.data() + 1, hr.data(), elems * sizeof(__half)) == 0, "wide128 dense unaligned F16FromBf16 mismatch");
                check(std::memcmp(b_un.data() + 1, br.data(), elems * sizeof(__nv_bfloat16)) == 0, "wide128 dense unaligned BF16 mismatch");

                if (dc.code == 5) {
                    // CUDA graph capture/replay of dense wide128 with explicit workspace.
                    DevBuf<float> dy_gr(elems);
                    const size_t ws_b = fmt->a8_workspace_bytes(m, n);
                    DevBuf<char> dws(std::max<size_t>(16, ws_b));
                    cudaStream_t gs = nullptr;
                    ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t gx = nullptr;
                    ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
                    fmt->project_a8(m, dx.p, dy_gr.p, A8OutMode::F32, n, gs, dws.p, nullptr);
                    ck(cudaStreamEndCapture(gs, &gr));
                    ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0));
                    ck(cudaGraphLaunch(gx, gs));
                    ck(cudaStreamSynchronize(gs));
                    cudaGraphExecDestroy(gx);
                    cudaGraphDestroy(gr);
                    cudaStreamDestroy(gs);
                    check(dy_gr.get(elems) == got_r, "wide128 dense graph capture mismatch");
                }
            }
        }
    }

    // 2. Grouped 128-col expert prefill (avg per 128-tile >= 48): bit-exact vs 32-col (host_counts == nullptr) across
    //    all 3 codes, rot_out = false/true, negative & >list_stride clamped slot counts, cw==3 odd tail (127),
    //    shared_row_map (W > a_batch), shared without shared_row_map (topk=2 -> a/topk), non-16B shared.q (+4 B),
    //    unshared paired (g, u) (per_assignment=false), bf16=false (F32), expert_down_a8, and CUDA graph capture.
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    const int hidden = 512, ff = 256, slots = 10;
    const int list_stride = 171;
    // Slot 0 has negative count (-3 -> clamped 0); slot 9 exceeds list_stride (221 -> clamped 171); slot 6 hits cw==3 (127).
    const int raw_counts[slots] = {-3, 0, 1, 47, 64, 65, 127, 128, 129, list_stride + 50};
    const int eff_counts[slots] = { 0, 0, 1, 47, 64, 65, 127, 128, 129, list_stride};
    const int a_batch = 0 + 0 + 1 + 47 + 64 + 65 + 127 + 128 + 129 + 171;  // 732 across 10 tiles128 (73.2 >= 48)
    const int W = 768;  // strictly > a_batch
    for (uint8_t code : {uint8_t(3), uint8_t(5), uint8_t(kFitqCodeFq6)}) {
        const bool rot_out = (code != 5);
        std::vector<uint8_t> signs(size_t(hidden / 8), uint8_t(0x69u ^ code));
        std::vector<std::vector<char>> g_raw(slots), u_raw(slots), d_raw(slots);
        std::vector<char> g_cat, u_cat, d_cat;
        size_t sb_g = 0, sb_u = 0, sb_d = 0;
        for (int s = 0; s < slots; ++s) {
            g_raw[s] = make_v2_payload(code, ff, hidden, rot_out, true, 3200u + uint32_t(code * 32 + s * 3), &signs);
            u_raw[s] = make_v2_payload(code, ff, hidden, !rot_out, true, 3200u + uint32_t(code * 32 + s * 3 + 1), &signs);
            d_raw[s] = make_v2_payload(code, hidden, ff, rot_out, true, 3200u + uint32_t(code * 32 + s * 3 + 2));
            sb_g = g_raw[s].size(); sb_u = u_raw[s].size(); sb_d = d_raw[s].size();
            g_cat.insert(g_cat.end(), g_raw[s].begin(), g_raw[s].end());
            u_cat.insert(u_cat.end(), u_raw[s].begin(), u_raw[s].end());
            d_cat.insert(d_cat.end(), d_raw[s].begin(), d_raw[s].end());
        }
        const Mat gb{up(g_cat.data(), g_cat.size()), GGML_FITQ2_EXPS, ff * slots, hidden, nullptr, efmt, nullptr, uint32_t(sb_g)};
        const Mat ub{up(u_cat.data(), u_cat.size()), GGML_FITQ2_EXPS, ff * slots, hidden, nullptr, efmt, nullptr, uint32_t(sb_u)};
        const Mat db{up(d_cat.data(), d_cat.size()), GGML_FITQ2_EXPS, hidden * slots, ff, nullptr, efmt, nullptr, uint32_t(sb_d)};
        const Mat sd = efmt->load_a8_input(g_raw[0], hidden, up, nullptr);

        const auto x_w = make_inputs(hidden, W, 3300u + code);
        DevBuf<float> d_xw(x_w.size());
        d_xw.put(x_w);
        DevBuf<char> d_sh(efmt->a8_act_bytes(hidden, W));
        const A8Act sh_w = efmt->a8_act_view(d_sh.p, hidden, W);
        efmt->act_a8(sd, d_xw.p, W, hidden, sh_w, nullptr);

        std::vector<int> counts(raw_counts, raw_counts + slots);
        std::vector<int> assigns(size_t(slots) * list_stride, 0), rmap(size_t(a_batch), 0);
        int pos_a = 0;
        for (int s = 0; s < slots; ++s) {
            for (int i = 0; i < eff_counts[s]; ++i) {
                assigns[size_t(s) * list_stride + i] = pos_a;
                rmap[pos_a] = (W - 1) - pos_a;
                ++pos_a;
            }
        }
        DevBuf<int> d_cnt(slots), d_asg(assigns.size()), d_rmap(a_batch);
        d_cnt.put(counts); d_asg.put(assigns); d_rmap.put(rmap);

        // Paired (g, u) with shared_row_map + negative/clamped counts: wide128 vs 32-col (BF16).
        DevBuf<__nv_bfloat16> dg_w(size_t(a_batch) * ff), du_w(size_t(a_batch) * ff);
        DevBuf<__nv_bfloat16> dg_32(size_t(a_batch) * ff), du_32(size_t(a_batch) * ff);
        A8ExpertRoutes r_wide{nullptr, d_cnt.p, d_asg.p, a_batch, 1, slots, list_stride, nullptr, 0, counts.data(), d_rmap.p};
        A8ExpertRoutes r_32 = r_wide;
        r_32.host_counts = nullptr;
        const size_t ex_wide = efmt->expert_a8_extra_bytes(ff, hidden, r_wide, true);
        const size_t ex_32 = efmt->expert_a8_extra_bytes(ff, hidden, r_32, true);
        check(ex_wide > 0 && ex_wide <= ex_32, "wide128 extra_bytes <= 32-col extra_bytes");
        DevBuf<char> d_ex_w(ex_wide), d_ex_32(ex_32);
        efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_wide, {dg_w.p}, {du_w.p}, true, nullptr, nullptr, sh_w, d_ex_w.p);
        efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_32, {dg_32.p}, {du_32.p}, true, nullptr, nullptr, sh_w, d_ex_32.p);

        // Unshared expert_down_a8 (per-assignment __half -> BF16): wide128 vs 32-col.
        const auto x_dn_f = make_inputs(ff, a_batch, 3400u + code);
        std::vector<__half> x_dn_h(x_dn_f.size());
        for (size_t i = 0; i < x_dn_f.size(); ++i) x_dn_h[i] = __float2half_rn(x_dn_f[i]);
        DevBuf<__half> d_xdn(x_dn_h.size());
        d_xdn.put(x_dn_h);
        DevBuf<__nv_bfloat16> dd_w(size_t(a_batch) * hidden), dd_32(size_t(a_batch) * hidden);
        A8ExpertRoutes rd_wide{nullptr, d_cnt.p, d_asg.p, a_batch, 1, slots, list_stride, nullptr, 0, counts.data(), nullptr};
        A8ExpertRoutes rd_32 = rd_wide;
        rd_32.host_counts = nullptr;
        DevBuf<char> d_ws_dn(efmt->a8_act_bytes(ff, a_batch));
        DevBuf<char> d_exd_w(efmt->expert_a8_extra_bytes(hidden, ff, rd_wide, false));
        DevBuf<char> d_exd_32(efmt->expert_a8_extra_bytes(hidden, ff, rd_32, false));
        efmt->expert_down_a8(db, hidden, d_xdn.p, rd_wide, {dd_w.p}, true, nullptr, d_ws_dn.p, d_exd_w.p);
        efmt->expert_down_a8(db, hidden, d_xdn.p, rd_32, {dd_32.p}, true, nullptr, d_ws_dn.p, d_exd_32.p);

        ck(cudaDeviceSynchronize());
        const auto gw = dg_w.get(size_t(a_batch) * ff), g32 = dg_32.get(size_t(a_batch) * ff);
        const auto uw = du_w.get(size_t(a_batch) * ff), u32 = du_32.get(size_t(a_batch) * ff);
        const auto dw = dd_w.get(size_t(a_batch) * hidden), d32 = dd_32.get(size_t(a_batch) * hidden);
        check(std::memcmp(gw.data(), g32.data(), gw.size() * sizeof(__nv_bfloat16)) == 0,
              "wide128 grouped gate bitwise mismatch vs 32-col");
        check(std::memcmp(uw.data(), u32.data(), uw.size() * sizeof(__nv_bfloat16)) == 0,
              "wide128 grouped up bitwise mismatch vs 32-col");
        check(std::memcmp(dw.data(), d32.data(), dw.size() * sizeof(__nv_bfloat16)) == 0,
              "wide128 grouped down bitwise mismatch vs 32-col");

        if (code == 3) {
            // (a) F32 output (bf16=false) + non-16B shared.q (+4 B offset) exact bitwise vs 32-col.
            DevBuf<float> dgf_w(size_t(a_batch) * ff), duf_w(size_t(a_batch) * ff);
            DevBuf<float> dgf_32(size_t(a_batch) * ff), duf_32(size_t(a_batch) * ff);
            DevBuf<char> d_sh_u(efmt->a8_act_bytes(hidden, W) + 16);
            const A8Act sh_u = efmt->a8_act_view(d_sh_u.p + 4, hidden, W);
            efmt->act_a8(sd, d_xw.p, W, hidden, sh_u, nullptr);
            efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_wide, {dgf_w.p}, {duf_w.p}, false, nullptr, nullptr, sh_u, d_ex_w.p);
            efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_32, {dgf_32.p}, {duf_32.p}, false, nullptr, nullptr, sh_w, d_ex_32.p);

            // (b) Shared with shared_row_map == nullptr & topk == 2 (hits a / routes.topk) AND unshared paired (g, u).
            const int tok2 = a_batch / 2;  // 732 / 2 = 366, exact a_batch = tok2 * 2
            A8ExpertRoutes r_tk2{nullptr, d_cnt.p, d_asg.p, tok2, 2, slots, list_stride, nullptr, 0, counts.data(), nullptr};
            A8ExpertRoutes r_tk2_32 = r_tk2;
            r_tk2_32.host_counts = nullptr;
            DevBuf<__nv_bfloat16> dg_tk_w(size_t(a_batch) * ff), du_tk_w(size_t(a_batch) * ff);
            DevBuf<__nv_bfloat16> dg_tk_32(size_t(a_batch) * ff), du_tk_32(size_t(a_batch) * ff);
            DevBuf<char> d_ex_tk_w(efmt->expert_a8_extra_bytes(ff, hidden, r_tk2, true));
            DevBuf<char> d_ex_tk_32(efmt->expert_a8_extra_bytes(ff, hidden, r_tk2_32, true));
            efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_tk2, {dg_tk_w.p}, {du_tk_w.p}, true, nullptr, nullptr, sh_w, d_ex_tk_w.p);
            efmt->expert_gateup_a8(gb, ub, ff, nullptr, r_tk2_32, {dg_tk_32.p}, {du_tk_32.p}, true, nullptr, nullptr, sh_w, d_ex_tk_32.p);

            // Unshared paired (g, u) with per_assignment=false (topk=2, const float * x).
            DevBuf<__nv_bfloat16> dg_un_w(size_t(a_batch) * ff), du_un_w(size_t(a_batch) * ff);
            DevBuf<__nv_bfloat16> dg_un_32(size_t(a_batch) * ff), du_un_32(size_t(a_batch) * ff);
            DevBuf<char> d_ws_un(2u * efmt->a8_act_bytes(hidden, a_batch));
            DevBuf<char> d_ex_un_w(efmt->expert_a8_extra_bytes(ff, hidden, r_tk2, false));
            DevBuf<char> d_ex_un_32(efmt->expert_a8_extra_bytes(ff, hidden, r_tk2_32, false));
            efmt->expert_gateup_a8(gb, ub, ff, d_xw.p, r_tk2, {dg_un_w.p}, {du_un_w.p}, true, nullptr, d_ws_un.p, {}, d_ex_un_w.p);
            efmt->expert_gateup_a8(gb, ub, ff, d_xw.p, r_tk2_32, {dg_un_32.p}, {du_un_32.p}, true, nullptr, d_ws_un.p, {}, d_ex_un_32.p);

            // (c) CUDA graph capture/replay of wide128 grouped up + down with explicit workspaces.
            DevBuf<__nv_bfloat16> du_gr(size_t(a_batch) * ff), dd_gr(size_t(a_batch) * hidden);
            cudaStream_t gs = nullptr;
            ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gx = nullptr;
            ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            efmt->expert_gateup_a8({}, ub, ff, nullptr, r_wide, {}, {du_gr.p}, true, gs, nullptr, sh_w, d_ex_w.p);
            efmt->expert_down_a8(db, hidden, d_xdn.p, rd_wide, {dd_gr.p}, true, gs, d_ws_dn.p, d_exd_w.p);
            ck(cudaStreamEndCapture(gs, &gr));
            ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0));
            ck(cudaGraphLaunch(gx, gs));
            ck(cudaStreamSynchronize(gs));
            cudaGraphExecDestroy(gx);
            cudaGraphDestroy(gr);
            cudaStreamDestroy(gs);

            ck(cudaDeviceSynchronize());
            check(dgf_w.get(size_t(a_batch) * ff) == dgf_32.get(size_t(a_batch) * ff),
                  "wide128 grouped F32 + non-16B shared.q gate mismatch");
            check(duf_w.get(size_t(a_batch) * ff) == duf_32.get(size_t(a_batch) * ff),
                  "wide128 grouped F32 + non-16B shared.q up mismatch");
            const auto gtw = dg_tk_w.get(size_t(a_batch) * ff), gt32 = dg_tk_32.get(size_t(a_batch) * ff);
            const auto utw = du_tk_w.get(size_t(a_batch) * ff), ut32 = du_tk_32.get(size_t(a_batch) * ff);
            check(std::memcmp(gtw.data(), gt32.data(), gtw.size() * sizeof(__nv_bfloat16)) == 0,
                  "wide128 grouped topk=2 shared gate mismatch");
            check(std::memcmp(utw.data(), ut32.data(), utw.size() * sizeof(__nv_bfloat16)) == 0,
                  "wide128 grouped topk=2 shared up mismatch");
            const auto guw = dg_un_w.get(size_t(a_batch) * ff), gu32 = dg_un_32.get(size_t(a_batch) * ff);
            const auto uuw = du_un_w.get(size_t(a_batch) * ff), uu32 = du_un_32.get(size_t(a_batch) * ff);
            check(std::memcmp(guw.data(), gu32.data(), guw.size() * sizeof(__nv_bfloat16)) == 0,
                  "wide128 grouped unshared paired gate mismatch");
            check(std::memcmp(uuw.data(), uu32.data(), uuw.size() * sizeof(__nv_bfloat16)) == 0,
                  "wide128 grouped unshared paired up mismatch");
            const auto ugr = du_gr.get(size_t(a_batch) * ff), dgr = dd_gr.get(size_t(a_batch) * hidden);
            check(std::memcmp(ugr.data(), u32.data(), ugr.size() * sizeof(__nv_bfloat16)) == 0,
                  "wide128 grouped graph up bitwise mismatch");
            check(std::memcmp(dgr.data(), d32.data(), dgr.size() * sizeof(__nv_bfloat16)) == 0,
                  "wide128 grouped graph down bitwise mismatch");
        }
    }
}

void test_decode_fused_norot_and_splitk() {
    std::printf("-- test_decode_fused_norot_and_splitk --\n");
    // Verify dense decode fused rot_out==1 (lm_head path), splits==2 (8320x4096), and routed down splits==2 (>512 regime).
    check(v2_split_k(5632, 262144, 1) == 1 && v2_split_k(5632, 15360, 4) == 2 && v2_split_k(5632, 5632, 4) == 4,
          "v2_split_k decode rules");
    check(v2_decode_splits(1536, 7168, 88, 1) == 2 && v2_decode_splits(7168, 1536, 48, 1) == 1,
          "v2_decode_splits rules (down splits=2, up splits=1)");
    check(v2_exact_workspace_bytes(262144, 5632, 8, true, 7u) == 0u,
          "fused mma8 rot_out=1 with shared_act needs zero workspace");
    check(v2_exact_workspace_bytes(262144, 5632, 8, true, 7u | (7u << 8)) > 0u,
          "unfused mma8 rot_out=128 still reserves accum workspace");

    OwnedPool dpool;
    auto dup = dpool.uploader();

    // 1. Dense fused mma8 (splits=1, rot_out=1): bit-exact vs unfused mma8 + epilogue across codes {3,5,8},
    //    n in {1, 2, 4, 7, 8}, all 4 A8OutModes, unaligned outputs with sentinel guards, and CUDA graphs
    //    (both shared_act zero-ws AND unshared explicit-ws with +1B unaligned workspace + lm_head >16384 shape)!
    for (const auto & [code, gguf_type] : std::vector<std::pair<uint8_t, uint32_t>>{
             {3u, GGML_FITQ2_FQ3P5}, {5u, GGML_FITQ2_FQ5}, {kFitqCodeFq6, GGML_FITQ2_FQ6}}) {
        const int rows = 256, cols = 512;  // cols < 2048 -> v2_split_k == 1
        const auto raw = make_v2_payload(code, rows, cols, /*rot_out=*/false, false, 4100u + code);
        const auto * fmt = weight_format(gguf_type);
        const Mat m = fmt->load(raw, rows, cols, dup, nullptr);
        check(fmt->a8_workspace_bytes(m, 8, true) == 0u, "rot_out=1 splits=1 shared_act workspace == 0");
        const auto x = make_inputs(cols, 8, 4200u + code);
        DevBuf<float> dx(x.size());
        dx.put(x);
        DevBuf<char> dact(fmt->a8_act_bytes(cols, 8));
        const A8Act sh = fmt->a8_act_view(dact.p, cols, 8);
        fmt->act_a8(m, dx.p, 8, cols, sh, nullptr);
        DevBuf<float> dacc(size_t(8) * rows);
        const V2Mma mma = (code == 3u) ? v2_mma_fq3p5 : (code == 5u ? v2_mma_fq5 : v2_mma_fq6);

        for (int n : {1, 2, 4, 7, 8}) {
            for (A8OutMode mode : {A8OutMode::F32, A8OutMode::BF16, A8OutMode::BF16AsF32, A8OutMode::F16FromBf16}) {
                const size_t elem_b = a8_out_elem_bytes(mode);
                const size_t out_b = size_t(n) * size_t(rows) * elem_b;
                const size_t guard_b = 16u;
                const size_t off = (n == 7) ? (guard_b + elem_b) : guard_b;
                DevBuf<char> dy_fused(off + out_b + guard_b), dy_ref(out_b);
                ck(cudaMemset(dy_fused.p, 0xA5, off + out_b + guard_b));
                fmt->project_a8(m, nullptr, dy_fused.p + off, mode, n, nullptr, nullptr, &sh);
                mma(m, sh, n, 8, 1, dacc.p, nullptr, mode, nullptr);
                v2_epilogue(m, dacc.p, dy_ref.p, mode, n, 1, nullptr);
                ck(cudaDeviceSynchronize());
                std::vector<char> hall(off + out_b + guard_b), hr(out_b);
                ck(cudaMemcpy(hall.data(), dy_fused.p, hall.size(), cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(hr.data(), dy_ref.p, out_b, cudaMemcpyDeviceToHost));
                check(std::memcmp(hall.data() + off, hr.data(), out_b) == 0,
                      "fused mma8 rot_out=1 must match unfused mma8+epilogue bitwise");
                for (size_t i = 0; i < off; ++i)
                    check(uint8_t(hall[i]) == 0xA5u, "fused mma8 leading guard untouched");
                for (size_t i = off + out_b; i < hall.size(); ++i)
                    check(uint8_t(hall[i]) == 0xA5u, "fused mma8 trailing guard untouched");
            }
        }
        if (code == kFitqCodeFq6) {
            // Shared-act zero-ws graph capture + unshared explicit-ws (+1B unaligned) graph capture.
            DevBuf<float> dy_gr(size_t(4) * rows), dy_gr_un(size_t(4) * rows), dy_eg(size_t(4) * rows);
            const size_t un_ws_b = fmt->a8_workspace_bytes(m, 8, false);
            check(un_ws_b == 16u + fitq2_act_buf_bytes(cols, 8), "unshared fused mma8 ws == 16 + act_buf");
            DevBuf<char> dun_ws(un_ws_b + 16u);
            fmt->project_a8(m, nullptr, dy_eg.p, A8OutMode::F32, 4, nullptr, nullptr, &sh);
            ck(cudaDeviceSynchronize());
            cudaStream_t gs = nullptr;
            ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gx = nullptr;
            ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
            fmt->project_a8(m, nullptr, dy_gr.p, A8OutMode::F32, 4, gs, nullptr, &sh);
            fmt->project_a8(m, dx.p, dy_gr_un.p, A8OutMode::F32, 4, gs, dun_ws.p + 1, nullptr);
            ck(cudaStreamEndCapture(gs, &gr));
            ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0));
            ck(cudaGraphLaunch(gx, gs));
            ck(cudaStreamSynchronize(gs));
            cudaGraphExecDestroy(gx);
            cudaGraphDestroy(gr);
            cudaStreamDestroy(gs);
            const auto eg_h = dy_eg.get(size_t(4) * rows);
            check(dy_gr.get(size_t(4) * rows) == eg_h, "fused mma8 rot_out=1 CUDA graph zero-ws bitwise parity");
            check(dy_gr_un.get(size_t(4) * rows) == eg_h, "fused mma8 rot_out=1 CUDA graph unshared +1B ws bitwise parity");
        }
    }

    // 1b. lm_head shape (rows=16512 > 16384, cols=4096, rot_out=false -> splits=1 fused) AND
    //     rot_out=false with splits=2 (rows=256, cols=2048 -> unfused path still works).
    {
        const auto * f6 = weight_format(GGML_FITQ2_FQ6);
        const int lm_r = 16512, lm_c = 4096, lm_n = 2;
        const auto raw_lm = make_v2_payload(kFitqCodeFq6, lm_r, lm_c, /*rot_out=*/false, false, 4250u);
        const Mat mlm = f6->load(raw_lm, lm_r, lm_c, dup, nullptr);
        check(f6->a8_workspace_bytes(mlm, 8, true) == 0u, "lm_head 16512x4096 rot_out=1 shared ws == 0");
        const auto xlm = make_inputs(lm_c, lm_n, 4251u);
        DevBuf<float> dxlm(xlm.size()), dylm(size_t(lm_n) * lm_r), dylm_ref(size_t(lm_n) * lm_r);
        dxlm.put(xlm);
        DevBuf<char> dact_lm(f6->a8_act_bytes(lm_c, lm_n));
        const A8Act sh_lm = f6->a8_act_view(dact_lm.p, lm_c, lm_n);
        f6->act_a8(mlm, dxlm.p, lm_n, lm_c, sh_lm, nullptr);
        DevBuf<float> dacc_lm(size_t(lm_n) * lm_r);
        f6->project_a8(mlm, nullptr, dylm.p, A8OutMode::F32, lm_n, nullptr, nullptr, &sh_lm);
        v2_mma_fq6(mlm, sh_lm, lm_n, 8, 1, dacc_lm.p, nullptr, A8OutMode::F32, nullptr);
        v2_epilogue(mlm, dacc_lm.p, dylm_ref.p, A8OutMode::F32, lm_n, 1, nullptr);
        ck(cudaDeviceSynchronize());
        check(dylm.get(size_t(lm_n) * lm_r) == dylm_ref.get(size_t(lm_n) * lm_r),
              "lm_head 16512x4096 rot_out=1 fused matches unfused bitwise");

        const int ur = 256, uc = 2048, un = 4;  // v2_split_k(2048, 256, 4) == 2 -> unfused even with rot_out=1
        const auto raw_u = make_v2_payload(kFitqCodeFq6, ur, uc, /*rot_out=*/false, false, 4260u);
        const Mat mu = f6->load(raw_u, ur, uc, dup, nullptr);
        check(f6->a8_workspace_bytes(mu, un, true) > 0u, "rot_out=1 with splits=2 stays unfused and reserves accum");
        const auto xu = make_inputs(uc, un, 4261u);
        DevBuf<float> dxu(xu.size()), dyu(size_t(un) * ur);
        dxu.put(xu);
        DevBuf<char> dwsu(f6->a8_workspace_bytes(mu, un, false));
        f6->project_a8(mu, dxu.p, dyu.p, A8OutMode::F32, un, nullptr, dwsu.p, nullptr);
        ck(cudaDeviceSynchronize());
        const auto got_u = dyu.get(size_t(un) * ur);
        std::vector<float> ref_u(ur);
        for (int t = 0; t < un; ++t) {
            fitq2_a8_block128_matvec(raw_u, xu.data() + size_t(t) * uc, ref_u.data(), ur, uc);
            for (int r = 0; r < ur; ++r)
                check(std::fabs(got_u[size_t(t) * ur + r] - ref_u[r]) <= 2e-3f, "rot_out=1 splits=2 unfused parity");
        }
    }

    // 2. Dense splits==2 (rows=8320 > 8192, cols=4096) parity vs CPU reference + CUDA graph capture.
    {
        const int rows = 8320, cols = 4096, n = 3;
        const auto * f5 = weight_format(GGML_FITQ2_FQ5);
        const auto raw = make_v2_payload(5, rows, cols, /*rot_out=*/true, false, 4301u);
        const Mat m = f5->load(raw, rows, cols, dup, nullptr);
        const auto x = make_inputs(cols, n, 4302u);
        DevBuf<float> dx(x.size()), dy(size_t(n) * rows), dy_gr(size_t(n) * rows);
        dx.put(x);
        DevBuf<char> dws(f5->a8_workspace_bytes(m, 8, false));
        f5->project_a8(m, dx.p, dy.p, A8OutMode::F32, n, nullptr, dws.p, nullptr);
        ck(cudaDeviceSynchronize());
        cudaStream_t gs = nullptr;
        ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        f5->project_a8(m, dx.p, dy_gr.p, A8OutMode::F32, n, gs, dws.p, nullptr);
        ck(cudaStreamEndCapture(gs, &gr));
        ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0));
        ck(cudaGraphLaunch(gx, gs));
        ck(cudaStreamSynchronize(gs));
        cudaGraphExecDestroy(gx);
        cudaGraphDestroy(gr);
        cudaStreamDestroy(gs);
        const auto got = dy.get(size_t(n) * rows);
        check(got == dy_gr.get(size_t(n) * rows), "dense splits=2 (8320x4096) graph bitwise parity");
        std::vector<float> ref(rows);
        for (int t = 0; t < n; ++t) {
            fitq2_a8_block128_matvec(raw, x.data() + size_t(t) * cols, ref.data(), rows, cols);
            double max_d = 0.0;
            for (int r = 0; r < rows; ++r) max_d = std::max<double>(max_d, std::fabs(got[size_t(t) * rows + r] - ref[r]));
            check(max_d <= 2e-3, "dense splits=2 (8320x4096) parity vs CPU ref");
        }
    }

    // 3. Routed down splits==2 in the >512 regime (rows=512 <= 2048, cols=4096, K=12, n=4 -> a=48,
    //    a*(rows/32)=768 > 512): genuinely exercises the cols>=4096 && rows<=2048 rule for both
    //    single (down) and paired (gateup) projections, flat & dedup + CUDA graph capture.
    {
        const auto * efmt = weight_format(GGML_FITQ2_EXPS);
        const int rows = 512, cols = 4096, n_exp = 12, tokens = 4, topk = 12, a = tokens * topk;
        check(int64_t(a) * ((rows + 31) / 32) > 512 && v2_decode_splits(rows, cols, a, 1) == 2 &&
              v2_decode_splits(rows, cols, a, 2) == 2,
              "routed down splits=2 test genuinely exercises >512 cols>=4096&&rows<=2048 branch");
        std::vector<std::vector<char>> raws(n_exp);
        for (int e = 0; e < n_exp; ++e) raws[e] = make_v2_payload(3, rows, cols, true, true, 4400u + uint32_t(e));
        const size_t sb = raws[0].size();
        std::vector<char> host_bank(size_t(n_exp) * sb);
        for (int e = 0; e < n_exp; ++e) std::memcpy(host_bank.data() + size_t(e) * sb, raws[e].data(), sb);
        const Mat db{dup(host_bank.data(), host_bank.size()), GGML_FITQ2_EXPS, rows * n_exp, cols, nullptr, efmt, nullptr, uint32_t(sb)};

        std::vector<int> slots(a), dmap;
        constexpr int kDS = tqllm_cuda::kDedupStride, kDC = tqllm_cuda::kDedupCols;
        for (int t = 0; t < tokens; ++t)
            for (int k = 0; k < topk; ++k) slots[size_t(t) * topk + k] = k;
        for (int e = 0; e < n_exp; ++e) {
            std::vector<int> ent(kDS, 0);
            ent[0] = e; ent[1] = tokens;
            for (int t = 0; t < tokens; ++t) { ent[2 + t] = t; ent[2 + kDC + t] = t * topk + e; }
            dmap.insert(dmap.end(), ent.begin(), ent.end());
        }
        const auto x_f = make_inputs(cols, a, 4450u);
        std::vector<__half> x_h(x_f.size());
        for (size_t i = 0; i < x_f.size(); ++i) x_h[i] = __float2half_rn(x_f[i]);
        DevBuf<int> d_sl(slots.size()), d_dm(dmap.size());
        d_sl.put(slots); d_dm.put(dmap);
        DevBuf<__half> dx(x_h.size());
        dx.put(x_h);
        DevBuf<float> dy_flat(size_t(a) * rows), dy_dedup(size_t(a) * rows);
        A8ExpertRoutes r_fl{d_sl.p, nullptr, nullptr, tokens, topk};
        A8ExpertRoutes r_dd{d_sl.p, nullptr, nullptr, tokens, topk, 0, 0, d_dm.p, n_exp};
        const size_t ex_b = efmt->expert_a8_extra_bytes(rows, cols, r_fl, false);
        const size_t ex_paired_b = efmt->expert_a8_extra_bytes(rows, cols, r_fl, true);
        check(ex_b == size_t(2) * size_t(a) * size_t(rows) * sizeof(float),
              "down splits=2 >512 extra_bytes == 2*a*rows*4");
        check(ex_paired_b == size_t(4) * size_t(a) * size_t(rows) * sizeof(float),
              "paired splits=2 >512 extra_bytes == 4*a*rows*4");
        DevBuf<char> dws(efmt->a8_act_bytes(cols, a)), dex(ex_b);
        efmt->expert_down_a8(db, rows, dx.p, r_fl, {dy_flat.p}, false, nullptr, dws.p, dex.p);
        ck(cudaDeviceSynchronize());

        cudaStream_t gs = nullptr;
        ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        efmt->expert_down_a8(db, rows, dx.p, r_dd, {dy_dedup.p}, false, gs, dws.p, dex.p);
        ck(cudaStreamEndCapture(gs, &gr));
        ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0));
        ck(cudaGraphLaunch(gx, gs));
        ck(cudaStreamSynchronize(gs));
        cudaGraphExecDestroy(gx);
        cudaGraphDestroy(gr);
        cudaStreamDestroy(gs);

        const auto fl = dy_flat.get(size_t(a) * rows), dd = dy_dedup.get(size_t(a) * rows);
        std::vector<float> ref_row(rows), x_row(cols);
        for (int idx : {0, 11, 24, 47}) {
            for (int c = 0; c < cols; ++c) x_row[c] = __half2float(x_h[size_t(idx) * cols + c]);
            fitq2_a8_block128_matvec(raws[slots[idx]], x_row.data(), ref_row.data(), rows, cols);
            for (int r = 0; r < rows; ++r) {
                const size_t o = size_t(idx) * rows + r;
                check(std::fabs(fl[o] - ref_row[r]) <= 2e-3f, "down splits=2 flat parity");
                check(std::fabs(dd[o] - ref_row[r]) <= 2e-3f, "down splits=2 dedup graph parity");
            }
        }

        // Paired gate+up in the same >512 splits=2 regime (with explicit paired extra workspace in CUDA graph).
        const auto x_tok = make_inputs(cols, tokens, 4460u);
        DevBuf<float> dx_tok(x_tok.size()), dg_out(size_t(a) * rows), du_out(size_t(a) * rows);
        dx_tok.put(x_tok);
        DevBuf<char> dws_p(size_t(2) * efmt->a8_act_bytes(cols, a)), dex_p(ex_paired_b);
        cudaStream_t pgs = nullptr;
        ck(cudaStreamCreateWithFlags(&pgs, cudaStreamNonBlocking));
        cudaGraph_t pgr = nullptr;
        cudaGraphExec_t pgx = nullptr;
        ck(cudaStreamBeginCapture(pgs, cudaStreamCaptureModeGlobal));
        efmt->expert_gateup_a8(db, db, rows, dx_tok.p, r_dd, {dg_out.p}, {du_out.p}, false, pgs, dws_p.p, {}, dex_p.p);
        ck(cudaStreamEndCapture(pgs, &pgr));
        ck(cudaGraphInstantiate(&pgx, pgr, nullptr, nullptr, 0));
        ck(cudaGraphLaunch(pgx, pgs));
        ck(cudaStreamSynchronize(pgs));
        cudaGraphExecDestroy(pgx);
        cudaGraphDestroy(pgr);
        cudaStreamDestroy(pgs);
        const auto gh = dg_out.get(size_t(a) * rows), uh = du_out.get(size_t(a) * rows);
        check(gh == uh, "paired gateup splits=2 >512 identical banks match bitwise");
        for (int idx : {0, 23, 47}) {
            const int tk = idx / topk;
            fitq2_a8_block128_matvec(raws[slots[idx]], x_tok.data() + size_t(tk) * cols, ref_row.data(), rows, cols);
            for (int r = 0; r < rows; ++r)
                check(std::fabs(gh[size_t(idx) * rows + r] - ref_row[r]) <= 2e-3f, "paired gateup splits=2 >512 parity");
        }
    }
}

void test_negative_contracts() {
    std::printf("-- test_negative_contracts --\n");
    const auto * fmt = weight_format(GGML_FITQ2_FQ5);
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    OwnedPool pool;

    auto bad = make_v2_payload(5, 128, 128, true, false, 1111u);
    bad[0] = 'X';
    expect_throw([&] { (void) fmt->load(bad, 128, 128, pool.uploader(), nullptr); }, "bad magic");

    // Reject v1-flagged payload under GGML_FITQ2_FQ5 host dequant.
    auto v1_flag = make_v2_payload(5, 128, 128, true, false, 1112u);
    FitqMat h1{};
    std::memcpy(&h1, v1_flag.data(), sizeof h1);
    h1.flags = 3u;
    std::memcpy(v1_flag.data(), &h1, sizeof h1);
    std::vector<float> dq(128 * 128);
    expect_throw([&] { dequantize_host_rows(GGML_FITQ2_FQ5, v1_flag.data(), v1_flag.size(), dq.data(), 128, 128); },
                 "v1 payload under GGML_FITQ2_FQ5 host dequant");

    // Slot layout & load_into refusal cases (must return false, not throw!).
    size_t sb = 0;
    check(!efmt->expert_slot_layout(GGML_FITQ2_EXPS, 144, 128, 1024, sb), "non-128 rows must fail slot layout");
    check(!efmt->expert_slot_layout(GGML_FITQ2_EXPS, 128, 128, 100, sb), "non-64 slot bytes must fail slot layout");
    const auto slot_raw = make_v2_payload(3, 128, 128, true, true, 1113u);
    alignas(16) std::vector<char> dst(slot_raw.size() + 32, 0);
    Mat out{};
    check(!efmt->load_into(nullptr, slot_raw.size(), 128, 128, dst.data(), slot_raw.size(), nullptr, 0, out), "null raw");
    check(!efmt->load_into(slot_raw.data(), slot_raw.size(), 128, 128, nullptr, slot_raw.size(), nullptr, 0, out), "null dst");
    check(!efmt->load_into(slot_raw.data(), slot_raw.size(), 128, 128, dst.data() + 1, slot_raw.size(), nullptr, 0, out), "unaligned dst");
    check(!efmt->load_into(slot_raw.data(), slot_raw.size(), 128, 128, dst.data(), slot_raw.size() - 64, nullptr, 0, out), "short dst");
    check(!efmt->load_into(slot_raw.data(), slot_raw.size(), 128, 128, dst.data(), slot_raw.size(), dst.data(), 16, out), "nonzero aux");
    check(!efmt->load_into(bad.data(), bad.size(), 128, 128, dst.data(), slot_raw.size(), nullptr, 0, out), "bad raw returns false");

    // Expert contract throws: null x in act_a8, out.dots != nullptr, both g/u null, matvec/dequant_h, negative gemm.
    const Mat loaded_d = fmt->load(make_v2_payload(5, 128, 128, true, false, 1114u), 128, 128, pool.uploader(), nullptr);
    DevBuf<char> act_b(fmt->a8_act_bytes(128, 1));
    const A8Act act_v = fmt->a8_act_view(act_b.p, 128, 1);
    expect_throw([&] { fmt->act_a8(loaded_d, nullptr, 1, 128, act_v, nullptr); }, "dense act_a8 null x");
    const Mat desc_m = efmt->load_a8_input(slot_raw, 128, pool.uploader(), nullptr);
    expect_throw([&] { efmt->act_a8(desc_m, nullptr, 1, 128, act_v, nullptr); }, "expert act_a8 null x");
    expect_throw([&] { efmt->act_a8(loaded_d, nullptr, 1, 128, act_v, nullptr); }, "expert act_a8 non-desc Mat");
    expect_throw([&] { efmt->matvec(desc_m, nullptr, nullptr, 1, nullptr); }, "expert matvec logic_error");
    expect_throw([&] { efmt->dequant_h(desc_m, nullptr, nullptr); }, "expert dequant_h logic_error");
    expect_throw([&] { (void) efmt->expert_gemm(desc_m, nullptr, nullptr, 128, nullptr, nullptr, -1, 1, 1, false, nullptr); },
                 "expert_gemm negative capacity");
    DevBuf<int> d_sl(1), d_dots(128);
    DevBuf<float> d_out(128);
    const Mat slot_m = efmt->load(slot_raw, 128, 128, pool.uploader(), nullptr);
    A8ExpertRoutes r1{d_sl.p, nullptr, nullptr, 1, 1};
    expect_throw([&] { efmt->expert_gateup_a8({}, {}, 128, nullptr, r1, {}, {}, false, nullptr); }, "both g and u null");
    expect_throw([&] { efmt->expert_gateup_a8({}, slot_m, 128, d_out.p, r1, {}, {d_out.p, d_dots.p}, false, nullptr); },
                 "out.dots rejected");
    int bad_hc[2] = {4, 4};
    A8ExpertRoutes r_bad_hc{nullptr, d_sl.p, d_sl.p, 2, 1, 2, 4, nullptr, 0, bad_hc};
    expect_throw([&] { (void) efmt->expert_a8_extra_bytes(128, 128, r_bad_hc, false); },
                 "host_counts exceeding route capacity rejected");
    expect_throw([&] { efmt->expert_gateup_a8(slot_m, {}, 128, d_out.p, r_bad_hc, {d_out.p}, {}, false, nullptr); },
                 "expert_gateup_a8 oversized host_counts rejected");
    expect_throw([&] { efmt->expert_down_a8(slot_m, 128, reinterpret_cast<const __half *>(d_out.p), r_bad_hc, {d_out.p}, false, nullptr); },
                 "expert_down_a8 oversized host_counts rejected");
    A8ExpertRoutes r_bad_rmap = r1;
    r_bad_rmap.shared_row_map = d_sl.p;
    expect_throw([&] { efmt->expert_gateup_a8(slot_m, {}, 128, d_out.p, r_bad_rmap, {d_out.p}, {}, false, nullptr); },
                 "shared_row_map without grouped routes/shared A8 rejected");
    const auto * fitq1_efmt = weight_format(GGML_FITQ_EXPS);
    if (fitq1_efmt && fitq1_efmt->has_expert_a8()) {
        check(!fitq1_efmt->has_expert_a8_shared_row_map(), "FITQ 1.0 does not advertise shared_row_map");
        A8ExpertRoutes r_f1{nullptr, d_sl.p, d_sl.p, 1, 1, 1, 1, nullptr, 0, nullptr, d_sl.p};
        expect_throw([&] { fitq1_efmt->expert_gateup_a8(slot_m, {}, 128, d_out.p, r_f1, {d_out.p}, {}, false, nullptr); },
                     "FITQ 1.0 rejects shared_row_map loudly");
    }
}

__device__ __forceinline__ float ref_clamped_relu_sqr_val(float x, float clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float c = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x / clamp_scale)) : x;
    return c * c;
}

__global__ void ref_clamped_relu_sqr_f32_k(const float * in, float * out, int n, float clamp_scale) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = ref_clamped_relu_sqr_val(in[i], clamp_scale);
}

__global__ void ref_clamped_relu_sqr_bf16_to_half_k(const __nv_bfloat16 * in, __half * out, int n, float clamp_scale) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = __float2half(ref_clamped_relu_sqr_val(__bfloat162float(in[i]), clamp_scale));
}

void test_fused_clamped_relu_sqr_parity() {
    std::printf("-- test_fused_clamped_relu_sqr_parity --\n");
    OwnedPool pool;
    auto up = pool.uploader();

    auto check_finite_nonzero_f32 = [](const std::vector<float> & v, const char * msg) {
        bool any_nz = false;
        for (float x : v) {
            check(std::isfinite(x), std::string(msg) + " (non-finite)");
            if (x != 0.0f) any_nz = true;
        }
        check(any_nz, std::string(msg) + " (all zeros)");
    };
    auto check_finite_nonzero_bf16 = [](const std::vector<__nv_bfloat16> & v, const char * msg) {
        bool any_nz = false;
        for (__nv_bfloat16 b : v) {
            const float x = __bfloat162float(b);
            check(std::isfinite(x), std::string(msg) + " (non-finite)");
            if (x != 0.0f) any_nz = true;
        }
        check(any_nz, std::string(msg) + " (all zeros)");
    };

    // 1. Dense project_a8_clamped_relu_sqr across fq3p5/fq5/fq6, rot_out={true,false}, decode (n=1,5) + prefill32 (n=16) + wide128 (n=64,133),
    //    unaligned scalar (!in_vec) input, all-zero warp skip, edge IEEE-754 inputs, BF16 output mode, and CUDA graph capture.
    const struct { uint32_t gguf; uint8_t code; int rows; int cols; bool rot_out; } dcases[] = {
        {GGML_FITQ2_FQ3P5, 3, 256, 256, true},
        {GGML_FITQ2_FQ5,   5, 256, 512, false},
        {GGML_FITQ2_FQ6,   kFitqCodeFq6, 128, 384, true},
    };
    uint32_t seed = 6100u;
    for (const auto & dc : dcases) {
        const auto * fmt = weight_format(dc.gguf);
        check(fmt != nullptr, "FITQ2 dense format registered");
        const auto raw = make_v2_payload(dc.code, dc.rows, dc.cols, dc.rot_out, false, seed++);
        const Mat m = fmt->load(raw, dc.rows, dc.cols, up, nullptr);
        for (int n : {1, 5, 16, 64, 133}) {
            auto xh = make_inputs(dc.cols, n, seed++);
            for (size_t i = 0; i < xh.size(); i += 7) xh[i] *= 8.0f;
            if (xh.size() >= 12) {
                xh[0] = -2.5f;
                xh[1] = 0.0f;
                xh[2] = -0.0f;
                xh[3] = 15.0f;
                xh[4] = std::numeric_limits<float>::quiet_NaN();
                xh[5] = -std::numeric_limits<float>::infinity();
            }
            // Add +1 leading pad so we can also test unaligned (!in_vec) input at dx.p + 1.
            std::vector<float> x_pad(xh.size() + 1u, 0.0f);
            std::memcpy(x_pad.data() + 1, xh.data(), xh.size() * sizeof(float));
            DevBuf<float> dx(xh.size()), dx_unaligned(x_pad.size()), dx_act(xh.size());
            DevBuf<float> dy_ref(size_t(n) * dc.rows), dy_fused(size_t(n) * dc.rows);
            dx.put(xh);
            dx_unaligned.put(x_pad);
            const size_t ws_b = fmt->a8_workspace_bytes(m, n, false);
            DevBuf<char> dws(std::max<size_t>(ws_b, 16));
            std::vector<float> y_clamp7, y_clamp0;
            for (float clamp : {7.0f, 0.0f, -7.0f}) {
                const int total = int(xh.size());
                ref_clamped_relu_sqr_f32_k<<<(total + 255) / 256, 256>>>(dx.p, dx_act.p, total, clamp);
                ck(cudaGetLastError());
                fmt->project_a8(m, dx_act.p, dy_ref.p, A8OutMode::F32, n, nullptr, dws.p, nullptr);
                check(fmt->project_a8_clamped_relu_sqr(m, dx.p, dy_fused.p, A8OutMode::F32, n, clamp, nullptr, dws.p),
                      "FITQ2 project_a8_clamped_relu_sqr returns true");
                ck(cudaDeviceSynchronize());
                const auto r = dy_ref.get(size_t(n) * dc.rows);
                const auto f = dy_fused.get(size_t(n) * dc.rows);
                check_finite_nonzero_f32(f, "dense fused clamped_relu_sqr");
                check(std::memcmp(r.data(), f.data(), r.size() * sizeof(float)) == 0,
                      "project_a8_clamped_relu_sqr matches clamped_relu_sqr_f32 + project_a8 bitwise");
                if (clamp == 7.0f) y_clamp7 = f;
                else if (clamp == 0.0f) y_clamp0 = f;
                if (n == 5 && clamp == 7.0f) {
                    // Unaligned scalar fallback (!in_vec) + BF16 output mode.
                    check(fmt->project_a8_clamped_relu_sqr(m, dx_unaligned.p + 1, dy_fused.p, A8OutMode::F32, n, clamp, nullptr, dws.p),
                          "unaligned dense project_a8_clamped_relu_sqr returns true");
                    ck(cudaDeviceSynchronize());
                    const auto fu = dy_fused.get(size_t(n) * dc.rows);
                    check(std::memcmp(r.data(), fu.data(), r.size() * sizeof(float)) == 0,
                          "unaligned (!in_vec) project_a8_clamped_relu_sqr matches bitwise");
                    DevBuf<__nv_bfloat16> dbf_ref(size_t(n) * dc.rows), dbf_fus(size_t(n) * dc.rows);
                    fmt->project_a8(m, dx_act.p, dbf_ref.p, A8OutMode::BF16, n, nullptr, dws.p, nullptr);
                    check(fmt->project_a8_clamped_relu_sqr(m, dx.p, dbf_fus.p, A8OutMode::BF16, n, clamp, nullptr, dws.p),
                          "dense BF16 project_a8_clamped_relu_sqr returns true");
                    ck(cudaDeviceSynchronize());
                    const auto br = dbf_ref.get(size_t(n) * dc.rows), bf = dbf_fus.get(size_t(n) * dc.rows);
                    check_finite_nonzero_bf16(bf, "dense BF16 fused clamped_relu_sqr");
                    check(std::memcmp(br.data(), bf.data(), br.size() * sizeof(__nv_bfloat16)) == 0,
                          "dense BF16 project_a8_clamped_relu_sqr matches bitwise");
                }
            }
            check(y_clamp7 != y_clamp0, "clamp_scale=7.0f produces distinct output from unclamped 0.0f");
            if (n == 1 && dc.code == 5) {
                // All-nonpositive block exercises warp-uniform __any_sync skip + +Inf clamp_scale edge case.
                std::vector<float> x_zero(size_t(dc.cols), -1.0f);
                x_zero[0] = 0.0f;
                x_zero[1] = -0.0f;
                x_zero[2] = -std::numeric_limits<float>::infinity();
                x_zero[3] = std::numeric_limits<float>::quiet_NaN();
                dx.put(x_zero);
                check(fmt->project_a8_clamped_relu_sqr(m, dx.p, dy_fused.p, A8OutMode::F32, 1,
                                                       std::numeric_limits<float>::infinity(), nullptr, dws.p),
                      "all-nonpositive +Inf clamp_scale returns true");
                ck(cudaDeviceSynchronize());
                const auto fz = dy_fused.get(size_t(dc.rows));
                for (float v : fz) check(v == 0.0f, "all-nonpositive block produces exact zero output");
            }
        }
    }

    // 2. Routed expert_down_a8_bf16_clamped_relu_sqr across flat decode, dedup (splits=1 & splits=2),
    //    grouped-32, grouped-wide128, unaligned (!in_vec) BF16 input, rot_out={false,true}, and F32/BF16 outputs.
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    check(efmt != nullptr, "FITQ2 experts format registered");
    const int L = 256, F = 384, S = 4;
    const auto slot0 = make_v2_payload(3, L, F, false, true, 6300u);
    std::vector<char> bank_h(size_t(S) * slot0.size());
    for (int s = 0; s < S; ++s) {
        const auto sp3 = make_v2_payload(3, L, F, false, true, 6300u + uint32_t(s));
        std::memcpy(bank_h.data() + size_t(s) * slot0.size(), sp3.data(), slot0.size());
    }
    const Mat d_bank{up(bank_h.data(), bank_h.size()), GGML_FITQ2_EXPS, L * S, F, nullptr, efmt, nullptr, uint32_t(slot0.size())};

    auto make_bf16_inputs = [&](int cols, int rows, uint32_t s_seed) {
        auto xf = make_inputs(cols, rows, s_seed);
        std::vector<__nv_bfloat16> xb(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) {
            float v = xf[i] * ((i % 5 == 0) ? 10.0f : 2.0f);
            if (i == 0) v = -4.0f;
            else if (i == 1) v = 0.0f;
            else if (i == 2) v = 14.0f;
            else if (i == 3) v = std::numeric_limits<float>::quiet_NaN();
            else if (i == 4) v = -std::numeric_limits<float>::infinity();
            else if (i == 5) v = 1.0078125f;  // exercises FP16-vs-BF16 intermediate rounding
            xb[i] = __float2bfloat16(v);
        }
        return xb;
    };

    // 2a. Flat decode (n=4, topk=2 -> a=8, with a skipped -1 slot) + unaligned BF16 + dedup splits=1
    {
        const int n = 4, topk = 2, a = n * topk;
        const std::vector<int> slots_h = {0, 2, -1, 1, 2, 0, 1, 3};
        DevBuf<int> d_slots(a);
        d_slots.put(slots_h);
        const auto xb = make_bf16_inputs(F, a, 6401u);
        std::vector<__nv_bfloat16> xb_pad(xb.size() + 1u, __float2bfloat16(0.0f));
        std::memcpy(xb_pad.data() + 1, xb.data(), xb.size() * sizeof(__nv_bfloat16));
        DevBuf<__nv_bfloat16> dxb(xb.size()), dxb_unaligned(xb_pad.size()), dy_ref(size_t(a) * L), dy_fus(size_t(a) * L);
        DevBuf<__half> dxh(xb.size());
        dxb.put(xb);
        dxb_unaligned.put(xb_pad);
        const A8ExpertRoutes r_flat{d_slots.p, nullptr, nullptr, n, topk};
        DevBuf<char> dws(efmt->a8_act_bytes(F, a));
        DevBuf<char> dex(std::max<size_t>(efmt->expert_a8_extra_bytes(L, F, r_flat, false), 16));
        // Dedup map matching slots_h = {0, 2, -1, 1, 2, 0, 1, 3} + trailing -1 sentinel group
        constexpr int kDedupStrideTest = 18;
        std::vector<int> dedup_h(5u * kDedupStrideTest, 0);
        auto set_grp = [&](int g, int sl, std::initializer_list<int> asgs) {
            int * p = dedup_h.data() + size_t(g) * kDedupStrideTest;
            p[0] = sl;
            p[1] = int(asgs.size());
            int k = 0;
            for (int a_idx : asgs) {
                p[2 + k] = a_idx / topk;
                p[10 + k] = a_idx;
                ++k;
            }
        };
        set_grp(0, 0, {0, 5});
        set_grp(1, 1, {3, 6});
        set_grp(2, 2, {1, 4});
        set_grp(3, 3, {7});
        set_grp(4, -1, {});
        DevBuf<int> d_dedup(dedup_h.size());
        d_dedup.put(dedup_h);
        const A8ExpertRoutes r_dedup{d_slots.p, nullptr, nullptr, n, topk, 0, 0, d_dedup.p, 5};
        const __nv_bfloat16 sentinel_bf16 = __float2bfloat16(-13.5f);
        std::vector<__nv_bfloat16> init_buf(size_t(a) * L, sentinel_bf16);
        for (float clamp : {7.0f, 0.0f}) {
            dy_ref.put(init_buf);
            dy_fus.put(init_buf);
            const int total = int(xb.size());
            ref_clamped_relu_sqr_bf16_to_half_k<<<(total + 255) / 256, 256>>>(dxb.p, dxh.p, total, clamp);
            ck(cudaGetLastError());
            efmt->expert_down_a8(d_bank, L, dxh.p, r_flat, {dy_ref.p}, true, nullptr, dws.p, dex.p);
            check(efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, dxb.p, clamp, r_flat, {dy_fus.p}, true, nullptr, dws.p, dex.p),
                  "FITQ2 flat expert_down_a8_bf16_clamped_relu_sqr returns true");
            ck(cudaDeviceSynchronize());
            const auto r = dy_ref.get(size_t(a) * L);
            const auto f = dy_fus.get(size_t(a) * L);
            check_finite_nonzero_bf16(f, "flat routed fused clamped_relu_sqr");
            check(std::memcmp(r.data(), f.data(), r.size() * sizeof(__nv_bfloat16)) == 0,
                  "expert_down_a8_bf16_clamped_relu_sqr flat decode matches bitwise");
            // Verify skipped slot (assign 2) kept untouched sentinel bytes.
            for (int r_i = 0; r_i < L; ++r_i) {
                check(std::memcmp(&f[2u * L + size_t(r_i)], &sentinel_bf16, sizeof(sentinel_bf16)) == 0,
                      "skipped slot -1 row preserved untouched");
            }
            // Unaligned BF16 input (!in_vec -> v2_input_float(__nv_bfloat16)).
            dy_fus.put(init_buf);
            check(efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, dxb_unaligned.p + 1, clamp, r_flat, {dy_fus.p}, true, nullptr, dws.p, dex.p),
                  "unaligned BF16 expert_down_a8_bf16_clamped_relu_sqr returns true");
            ck(cudaDeviceSynchronize());
            const auto fu = dy_fus.get(size_t(a) * L);
            check(std::memcmp(r.data(), fu.data(), r.size() * sizeof(__nv_bfloat16)) == 0,
                  "unaligned (!in_vec) BF16 expert_down_a8_bf16_clamped_relu_sqr matches bitwise");
            // Dedup splits == 1 (fitq2_expert_dedup_fused_k).
            dy_ref.put(init_buf);
            dy_fus.put(init_buf);
            efmt->expert_down_a8(d_bank, L, dxh.p, r_dedup, {dy_ref.p}, true, nullptr, dws.p, dex.p);
            check(efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, dxb.p, clamp, r_dedup, {dy_fus.p}, true, nullptr, dws.p, dex.p),
                  "FITQ2 dedup splits=1 expert_down_a8_bf16_clamped_relu_sqr returns true");
            ck(cudaDeviceSynchronize());
            const auto rd = dy_ref.get(size_t(a) * L), fd = dy_fus.get(size_t(a) * L);
            check(std::memcmp(rd.data(), fd.data(), rd.size() * sizeof(__nv_bfloat16)) == 0,
                  "expert_down_a8_bf16_clamped_relu_sqr dedup splits=1 matches bitwise");
        }
        // Dedup splits == 2 (F=1024 >= 1024, fq5, rot_out=true, F32 output) -> fitq2_expert_dot_dedup_k + epilogue.
        const int F2 = 1024;
        const auto s2_0 = make_v2_payload(5, L, F2, true, true, 6450u);
        std::vector<char> bank2_h(size_t(S) * s2_0.size());
        for (int s = 0; s < S; ++s) {
            const auto sp5 = make_v2_payload(5, L, F2, true, true, 6450u + uint32_t(s));
            std::memcpy(bank2_h.data() + size_t(s) * s2_0.size(), sp5.data(), s2_0.size());
        }
        const Mat d_bank2{up(bank2_h.data(), bank2_h.size()), GGML_FITQ2_EXPS, L * S, F2, nullptr, efmt, nullptr, uint32_t(s2_0.size())};
        const auto xb2 = make_bf16_inputs(F2, a, 6460u);
        DevBuf<__nv_bfloat16> dxb2(xb2.size());
        DevBuf<__half> dxh2(xb2.size());
        DevBuf<float> dy2_ref(size_t(a) * L), dy2_fus(size_t(a) * L);
        dxb2.put(xb2);
        DevBuf<char> dws2(efmt->a8_act_bytes(F2, a));
        DevBuf<char> dex2(efmt->expert_a8_extra_bytes(L, F2, r_dedup, false));
        ck(cudaMemset(dy2_ref.p, 0, size_t(a) * L * sizeof(float)));
        ck(cudaMemset(dy2_fus.p, 0, size_t(a) * L * sizeof(float)));
        ref_clamped_relu_sqr_bf16_to_half_k<<<(int(xb2.size()) + 255) / 256, 256>>>(dxb2.p, dxh2.p, int(xb2.size()), 7.0f);
        ck(cudaGetLastError());
        efmt->expert_down_a8(d_bank2, L, dxh2.p, r_dedup, {dy2_ref.p}, /*bf16=*/false, nullptr, dws2.p, dex2.p);
        check(efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank2, L, dxb2.p, 7.0f, r_dedup, {dy2_fus.p}, /*bf16=*/false, nullptr, dws2.p, dex2.p),
              "FITQ2 dedup splits=2 F32 expert_down_a8_bf16_clamped_relu_sqr returns true");
        ck(cudaDeviceSynchronize());
        const auto r2 = dy2_ref.get(size_t(a) * L), f2 = dy2_fus.get(size_t(a) * L);
        check_finite_nonzero_f32(f2, "dedup splits=2 F32 fused clamped_relu_sqr");
        check(std::memcmp(r2.data(), f2.data(), r2.size() * sizeof(float)) == 0,
              "expert_down_a8_bf16_clamped_relu_sqr dedup splits=2 (F=1024, fq5, rot_out=true, F32) matches bitwise");
    }

    // 2b. Grouped 32-col (avg=10) and grouped wide-128 (avg=68) + CUDA graph capture/replay
    for (int active_a : {40, 272}) {
        std::vector<int> counts(size_t(S), 0);
        const int cap = (active_a + S - 1) / S + 4;
        std::vector<int> groups(size_t(S) * cap, 0);
        for (int i = 0; i < active_a; ++i) {
            const int sl = i % S;
            groups[size_t(sl) * cap + counts[size_t(sl)]++] = i;
        }
        DevBuf<int> d_cnt(S), d_grp(groups.size());
        d_cnt.put(counts);
        d_grp.put(groups);
        const auto xb = make_bf16_inputs(F, active_a, 6500u + uint32_t(active_a));
        DevBuf<__nv_bfloat16> dxb(xb.size()), dy_ref(size_t(active_a) * L), dy_fus(size_t(active_a) * L);
        DevBuf<__half> dxh(xb.size());
        dxb.put(xb);
        const A8ExpertRoutes r_grp{nullptr, d_cnt.p, d_grp.p, active_a, 1, S, cap, nullptr, 0, counts.data(), nullptr};
        DevBuf<char> dws(efmt->a8_act_bytes(F, active_a));
        DevBuf<char> dex(efmt->expert_a8_extra_bytes(L, F, r_grp, false));
        for (float clamp : {7.0f, 0.0f}) {
            const int total = int(xb.size());
            ref_clamped_relu_sqr_bf16_to_half_k<<<(total + 255) / 256, 256>>>(dxb.p, dxh.p, total, clamp);
            ck(cudaGetLastError());
            efmt->expert_down_a8(d_bank, L, dxh.p, r_grp, {dy_ref.p}, true, nullptr, dws.p, dex.p);
            check(efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, dxb.p, clamp, r_grp, {dy_fus.p}, true, nullptr, dws.p, dex.p),
                  "FITQ2 grouped expert_down_a8_bf16_clamped_relu_sqr returns true");
            ck(cudaDeviceSynchronize());
            const auto r = dy_ref.get(size_t(active_a) * L);
            const auto f = dy_fus.get(size_t(active_a) * L);
            check_finite_nonzero_bf16(f, "grouped routed fused clamped_relu_sqr");
            check(std::memcmp(r.data(), f.data(), r.size() * sizeof(__nv_bfloat16)) == 0,
                  "expert_down_a8_bf16_clamped_relu_sqr grouped matches bitwise");
        }
    }

    // 2c. CUDA graph capture/replay for both fused entry points (succeeds with workspace, throws with null workspace).
    {
        cudaStream_t gs = nullptr;
        ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        const auto * f5 = weight_format(GGML_FITQ2_FQ5);
        const Mat m5 = f5->load(make_v2_payload(5, 128, 256, true, false, 6580u), 128, 256, up, gs);
        DevBuf<float> gx(256), gy_eager(128), gy_graph(128);
        gx.put(make_inputs(256, 1, 6581u));
        DevBuf<char> gws(f5->a8_workspace_bytes(m5, 1, false));
        check(f5->project_a8_clamped_relu_sqr(m5, gx.p, gy_eager.p, A8OutMode::F32, 1, 7.0f, gs, gws.p),
              "dense eager graph ref");
        ck(cudaStreamSynchronize(gs));

        const std::vector<int> sl1 = {0};
        DevBuf<int> d_sl1(1);
        d_sl1.put(sl1);
        const auto xb1 = make_bf16_inputs(F, 1, 6582u);
        DevBuf<__nv_bfloat16> gxb(xb1.size()), gye_eager(L), gye_graph(L);
        gxb.put(xb1);
        const A8ExpertRoutes r1{d_sl1.p, nullptr, nullptr, 1, 1};
        DevBuf<char> gews(efmt->a8_act_bytes(F, 1));
        DevBuf<char> geex(std::max<size_t>(efmt->expert_a8_extra_bytes(L, F, r1, false), 16));
        check(efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, gxb.p, 7.0f, r1, {gye_eager.p}, true, gs, gews.p, geex.p),
              "expert eager graph ref");
        ck(cudaStreamSynchronize(gs));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
        check(f5->project_a8_clamped_relu_sqr(m5, gx.p, gy_graph.p, A8OutMode::F32, 1, 7.0f, gs, gws.p),
              "dense graph capture");
        check(efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, gxb.p, 7.0f, r1, {gye_graph.p}, true, gs, gews.p, geex.p),
              "expert graph capture");
        ck(cudaStreamEndCapture(gs, &graph));
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        ck(cudaGraphLaunch(exec, gs));
        ck(cudaStreamSynchronize(gs));
        ck(cudaGraphExecDestroy(exec));
        ck(cudaGraphDestroy(graph));

        const auto de = gy_eager.get(128), dg = gy_graph.get(128);
        check(std::memcmp(de.data(), dg.data(), de.size() * sizeof(float)) == 0,
              "dense project_a8_clamped_relu_sqr CUDA graph replay bitwise exact");
        const auto ee = gye_eager.get(L), eg = gye_graph.get(L);
        check(std::memcmp(ee.data(), eg.data(), ee.size() * sizeof(__nv_bfloat16)) == 0,
              "expert_down_a8_bf16_clamped_relu_sqr CUDA graph replay bitwise exact");

        // Null workspace inside capture must throw cleanly.
        ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
        expect_throw([&] { (void)f5->project_a8_clamped_relu_sqr(m5, gx.p, gy_graph.p, A8OutMode::F32, 1, 7.0f, gs, nullptr); },
                     "dense project_a8_clamped_relu_sqr throws on null workspace in capture");
        cudaGraph_t dummy = nullptr;
        (void)cudaStreamEndCapture(gs, &dummy);
        if (dummy) (void)cudaGraphDestroy(dummy);
        ck(cudaStreamDestroy(gs));
    }

    // 3. Negative checks: invalid inputs/shapes throw on FITQ2; non-FITQ2 formats cleanly return false.
    const auto * f5 = weight_format(GGML_FITQ2_FQ5);
    const Mat m5 = f5->load(make_v2_payload(5, 128, 128, true, false, 6600u), 128, 128, up, nullptr);
    DevBuf<float> dout(128);
    check(f5->project_a8_clamped_relu_sqr(m5, nullptr, nullptr, A8OutMode::F32, 0, 7.0f, nullptr, nullptr),
          "project_a8_clamped_relu_sqr tokens=0 is a safe no-op");
    expect_throw([&] { (void)f5->project_a8_clamped_relu_sqr(m5, nullptr, dout.p, A8OutMode::F32, 1, 7.0f, nullptr, nullptr); },
                 "project_a8_clamped_relu_sqr rejects null x");
    expect_throw([&] { (void)f5->project_a8_clamped_relu_sqr(m5, dout.p, nullptr, A8OutMode::F32, 1, 7.0f, nullptr, nullptr); },
                 "project_a8_clamped_relu_sqr rejects null y");
    Mat bad_m = m5;
    bad_m.rows = 0;
    expect_throw([&] { (void)f5->project_a8_clamped_relu_sqr(bad_m, dout.p, dout.p, A8OutMode::F32, 1, 7.0f, nullptr, nullptr); },
                 "project_a8_clamped_relu_sqr rejects rows==0 without hanging");
    bad_m = m5;
    bad_m.meta = nullptr;
    expect_throw([&] { (void)f5->project_a8_clamped_relu_sqr(bad_m, dout.p, dout.p, A8OutMode::F32, 1, 7.0f, nullptr, nullptr); },
                 "project_a8_clamped_relu_sqr rejects null meta");
    DevBuf<int> d_sl_neg(1);
    const std::array<int, 1> z0{0};
    d_sl_neg.put(z0);
    const A8ExpertRoutes r_neg{d_sl_neg.p, nullptr, nullptr, 1, 1};
    expect_throw([&] { (void)efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, nullptr, 7.0f, r_neg, {dout.p}, true, nullptr); },
                 "FITQ2 experts reject null x");
    expect_throw([&] { (void)efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, reinterpret_cast<const __nv_bfloat16 *>(dout.p), 7.0f, r_neg, {nullptr}, true, nullptr); },
                 "FITQ2 experts reject null ed.values");
    expect_throw([&] { (void)efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, reinterpret_cast<const __nv_bfloat16 *>(dout.p), 7.0f, r_neg, {dout.p, d_sl_neg.p}, true, nullptr); },
                 "FITQ2 experts reject non-null ed.dots");
    A8ExpertRoutes r_rmap = r_neg;
    r_rmap.shared_row_map = d_sl_neg.p;
    expect_throw([&] { (void)efmt->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, reinterpret_cast<const __nv_bfloat16 *>(dout.p), 7.0f, r_rmap, {dout.p}, true, nullptr); },
                 "FITQ2 experts reject shared_row_map on fused down");
    const auto * f1 = weight_format(GGML_FITQ_T4);
    if (f1) {
        check(!f1->project_a8_clamped_relu_sqr(m5, dout.p, dout.p, A8OutMode::F32, 1, 7.0f, nullptr, nullptr),
              "FITQ 1.0 returns false for project_a8_clamped_relu_sqr");
    }
    const auto * bf16_fmt = weight_format(GGML_BF16);
    if (bf16_fmt) {
        check(!bf16_fmt->project_a8_clamped_relu_sqr(m5, dout.p, dout.p, A8OutMode::F32, 1, 7.0f, nullptr, nullptr),
              "BF16 returns false for project_a8_clamped_relu_sqr");
    }
    const auto * e1 = weight_format(GGML_FITQ_EXPS);
    if (e1) {
        A8ExpertRoutes r1{nullptr, nullptr, nullptr, 1, 1};
        check(!e1->expert_down_a8_bf16_clamped_relu_sqr(d_bank, L, nullptr, 7.0f, r1, {dout.p}, true, nullptr),
              "FITQ 1.0 experts return false for expert_down_a8_bf16_clamped_relu_sqr");
    }
}

void bench_422b_prefill_shapes() {
    std::printf("-- bench_422b_prefill_shapes --\n");
    const auto * f5 = weight_format(GGML_FITQ2_FQ5);
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    OwnedPool pool;
    auto up = pool.uploader();
    auto time_ms = [](auto && fn, int warmup, int reps) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        ck(cudaEventCreate(&e0)); ck(cudaEventCreate(&e1));
        ck(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) fn();
        ck(cudaEventRecord(e1));
        ck(cudaEventSynchronize(e1));
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1));
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return double(ms) / double(reps);
    };
    // 1. Dense fq5 prefill across real NemoChonk 422B shapes (n=512)
    for (int R : {15360, 7680, 7168, 5632, 5120, 2560, 1536}) {
        const int C = 5632, N = 512;
        const auto raw = make_v2_payload(5, R, C, true, false, 2024u + uint32_t(R));
        const Mat m = f5->load(raw, R, C, up, nullptr);
        DevBuf<float> dx(size_t(N) * C), dy(size_t(N) * R);
        dx.put(make_inputs(C, N, 2026u));
        DevBuf<char> dact(f5->a8_act_bytes(C, N));
        const A8Act sh = f5->a8_act_view(dact.p, C, N);
        f5->act_a8(m, dx.p, N, C, sh, nullptr);
        const double ms = time_ms([&] { f5->project_a8(m, nullptr, dy.p, A8OutMode::F32, N, nullptr, nullptr, &sh); }, 3, 10);
        const double tflops = (2.0 * double(N) * R * C) / (ms * 1e9);
        std::printf("  dense fq5 %dx%d n=%d (shared A8): %.3f ms (%.1f TFLOPS)\n", R, C, N, ms, tflops);
    }
    // 2. Grouped fq3p5 expert prefill across 6K/12K/30K slot occupancies (up 7168x1536 and down 1536x7168)
    for (int active_slots : {40, 24, 20, 9}) {
        const int F = 7168, L = 1536, S = 40, A = 4096, W = 4096;
        std::vector<uint8_t> signs(size_t(L / 8), 0x5Au);
        const auto one = make_v2_payload(3, F, L, true, true, 2025u + uint32_t(active_slots), &signs);
        std::vector<char> bank_h(size_t(S) * one.size());
        for (int s = 0; s < S; ++s) std::memcpy(bank_h.data() + size_t(s) * one.size(), one.data(), one.size());
        const Mat u_bank{up(bank_h.data(), bank_h.size()), GGML_FITQ2_EXPS, F * S, L, nullptr, efmt, nullptr, uint32_t(one.size())};
        const Mat s_desc = efmt->load_a8_input(one, L, up, nullptr);
        const int cap = (A + active_slots - 1) / active_slots;
        std::vector<int> counts(S, 0), groups(size_t(S) * cap, 0), rmap(A, 0);
        for (int r = 0; r < A; ++r) {
            const int sl = r % active_slots;
            groups[size_t(sl) * cap + counts[sl]++] = r;
            rmap[r] = r % W;
        }
        DevBuf<int> d_cnt(S), d_grp(groups.size()), d_rmap(A);
        d_cnt.put(counts); d_grp.put(groups); d_rmap.put(rmap);
        DevBuf<float> dx(size_t(W) * L);
        dx.put(make_inputs(L, W, 2027u));
        DevBuf<__nv_bfloat16> dy(size_t(A) * F);
        DevBuf<char> dact(efmt->a8_act_bytes(L, W));
        const A8Act sh = efmt->a8_act_view(dact.p, L, W);
        efmt->act_a8(s_desc, dx.p, W, L, sh, nullptr);
        A8ExpertRoutes r_up{nullptr, d_cnt.p, d_grp.p, A, 1, S, cap, nullptr, 0, counts.data(), d_rmap.p};
        DevBuf<char> dex(efmt->expert_a8_extra_bytes(F, L, r_up, false));
        const double ms = time_ms([&] {
            efmt->expert_gateup_a8({}, u_bank, F, nullptr, r_up, {}, {dy.p}, true, nullptr, nullptr, sh, dex.p);
        }, 3, 10);
        const double tflops = (2.0 * double(A) * F * L) / (ms * 1e9);
        std::printf("  grouped fq3p5 up   7168x1536 A=%d (%2d/40 slots, avg=%3d): %.3f ms (%.1f TFLOPS)\n",
                    A, active_slots, A / active_slots, ms, tflops);
        if (active_slots == 24 || active_slots == 9) {
            const auto one_dn = make_v2_payload(3, L, F, false, true, 2100u + uint32_t(active_slots));
            std::vector<char> dbank_h(size_t(S) * one_dn.size());
            for (int s = 0; s < S; ++s) std::memcpy(dbank_h.data() + size_t(s) * one_dn.size(), one_dn.data(), one_dn.size());
            const Mat d_bank{up(dbank_h.data(), dbank_h.size()), GGML_FITQ2_EXPS, L * S, F, nullptr, efmt, nullptr, uint32_t(one_dn.size())};
            DevBuf<__half> dx_dn(size_t(A) * F);
            ck(cudaMemset(dx_dn.p, 0, size_t(A) * F * sizeof(__half)));
            DevBuf<__nv_bfloat16> dy_dn(size_t(A) * L);
            DevBuf<char> dws(efmt->a8_act_bytes(F, A));
            A8ExpertRoutes r_dn{nullptr, d_cnt.p, d_grp.p, A, 1, S, cap, nullptr, 0, counts.data(), nullptr};
            DevBuf<char> dex_dn(efmt->expert_a8_extra_bytes(L, F, r_dn, false));
            const double dms = time_ms([&] {
                efmt->expert_down_a8(d_bank, L, dx_dn.p, r_dn, {dy_dn.p}, true, nullptr, dws.p, dex_dn.p);
            }, 3, 10);
            const double dtflops = (2.0 * double(A) * L * F) / (dms * 1e9);
            std::printf("  grouped fq3p5 down 1536x7168 A=%d (%2d/40 slots, avg=%3d): %.3f ms (%.1f TFLOPS)\n",
                        A, active_slots, A / active_slots, dms, dtflops);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (!tqllm::has_mma_m16n8() && !tqllm::device_caps().dp4a) {
        std::printf("SKIP: FITQ2 kernels require sm_61+\n");
        return 77;
    }
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    test_dense_codes_and_shapes();
    test_shared_act_multichunk_and_cuda_graph();
    test_routed_experts_all_modes();
    test_wide128_dense_and_grouped_parity();
    test_decode_fused_norot_and_splitk();
    test_fused_clamped_relu_sqr_parity();
    test_negative_contracts();
    if (do_bench) bench_422b_prefill_shapes();
    std::printf("\nPASS: FITQ 2.0 CUDA kernels (dense, shared A8, graph capture, routed experts, contracts)\n");
    return 0;
}
