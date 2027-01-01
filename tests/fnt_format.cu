// FNT trellis expert format (src/formats/weight/fnt.cu / fnt.cpp, docs/reference/formats.md "FNT"):
//  - dequant_h equals an independent decoder written here from the format text (bit by bit window extraction, no
//    funnel shifts), rounded to FP16: bit-identical;
//  - dequantize_host (the CPU fallback / cold store) equals the same oracle in FP32: bit-identical;
//  - expert_matvec agrees with a double oracle (rotated FP16 inputs) and the plain-basis double product within FP error;
//  - dedup, grouped (prefill) and the plain matvec give the bits of expert_matvec per column; invalid ids give NaN;
//  - the same for FNT-kX (types 338-341: the 5 blocks of each 640-group mixed by a 5-point Hartley transform);
//  - the same for 512-weight groups (types 334-337, 342 for k = 8, 343 / 344 for k = 2 / 3: a scale per 4 blocks; Qwen4 MoE rows of 2048 and 512);
//  - the same for 768-weight groups (types 380-386: a scale per 6 blocks; NemoChonk's up matrices, 4096 rows of 768).
// Each run prints an FNV-1a hash of every kernel output, so the 640-group bits can be compared across builds.
#include "common.cuh"
#include "weight_format.hpp"
#include "device_caps.hpp"
#include "gguf.hpp"
#include "dequant.hpp"
#include "fnt.cuh"
#include "quant_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace tqllm;
static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }
static void require(bool ok, const char * msg) { if (!ok) throw std::runtime_error(msg); }
template <class T> struct Dev {
    T * p = nullptr;
    explicit Dev(size_t n) { check(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    void put(const std::vector<T> & x) { check(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) { std::vector<T> x(n); check(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return x; }
};
static const uint32_t S1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
static float sgn(int i) { return (S1[i / 32] >> (i % 32)) & 1u ? -1.f : 1.f; }

// independent oracle: the rotated-basis values of one group of nb blocks (FP32: FP16 code times the FP32 scale); kb 8 = TQT
// (tqt-c2-v1: 18-bit window, y = rotl((w * HA + HB) << 14, 16), formats.md "TQT")
static void oracle_group(const uint8_t * blk, int kb, float * out, int nb = 5) {
    const bool tqt = kb == 8 && nb == 1;  // TQT: a scale per 128; FNT8 (512-groups, nb 4) is the FNT code at k = 8
    uint16_t hs; std::memcpy(&hs, blk, 2);
    const float d = half_to_float(hs);
    for (int b = 0; b < nb; ++b) {
        const uint8_t * B = blk + 2 + b * kb * 8;
        const int nbits = kb * 64;
        for (int p = 0; p < 64; ++p) {
            uint32_t w = 0;
            for (int i = tqt ? 17 : 15; i >= 0; --i) {  // most significant first, unlike the format's own decoder
                const int bit = (p * kb + i) % nbits;
                w = (w << 1) | ((B[bit / 8] >> (bit % 8)) & 1u);
            }
            const uint32_t x = (w * 0x9E3779B1u + 0x7F4A7C15u) << 14;
            const uint32_t y = tqt ? (x << 16) | (x >> 16) : (w * 0x9E3779B1u + 0x7F4A7C15u) % 65536u;
            const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u, z2 = z * 0x297A2D39u + 0x7F4A7C15u;
            for (int e = 0; e < 2; ++e) {
                const uint16_t a = uint16_t((((z >> (16 * e)) & 0x8FFFu) ^ 0x3B60u)), c = uint16_t((((z2 >> (16 * e)) & 0x8FFFu) ^ 0x3B60u));
                const float v = __half2float(__float2half_rn(half_to_float(a) + half_to_float(c)));
                out[b * 128 + 2 * p + e] = v * d;
            }
        }
    }
}
// plain-basis value: D H y / sqrt(128) per 128, in fnt.cu's butterfly order
static void unrot(float * v) {
    for (int h = 1; h < 128; h *= 2)
        for (int i = 0; i < 128; ++i)
            if (!(i & h)) { const float a = v[i], c = v[i + h]; v[i] = a + c; v[i + h] = a - c; }
    for (int i = 0; i < 128; ++i) v[i] = v[i] * 0.08838834764831845f * sgn(i);
}
static void rot_f(const __half * x, float * v) {  // forward rotation of one 128-block in FP32
    for (int i = 0; i < 128; ++i) v[i] = __half2float(x[i]) * sgn(i);
    for (int h = 1; h < 128; h *= 2)
        for (int i = 0; i < 128; ++i)
            if (!(i & h)) { const float a = v[i], c = v[i + h]; v[i] = a + c; v[i + h] = a - c; }
    for (int i = 0; i < 128; ++i) v[i] *= 0.08838834764831845f;
}
// FNT-kX: the 5-point Hartley transform cas(2 pi i j / 5) / sqrt(5) (here from double, rounded to FP32) across the 5
// blocks of a 640-group, FMA chain in block order (fnt.cu mix5)
static float H5(int i, int j) { const double a = 2 * M_PI * i * j / 5; return float((std::cos(a) + std::sin(a)) / std::sqrt(5.0)); }
static void mix5(float * v) {  // v [5][128] in place
    float o[640];
    for (int b = 0; b < 5; ++b)
        for (int i = 0; i < 128; ++i) {
            float a = H5(b, 0) * v[i];
            for (int c = 1; c < 5; ++c) a = std::fma(H5(b, c), v[c * 128 + i], a);
            o[b * 128 + i] = a;
        }
    std::memcpy(v, o, sizeof(o));
}
static void rot_group(const __half * x, __half * o, bool mix, int nb = 5) {  // one group of an input row in the kernels' basis, FP16
    float v[768];
    for (int b = 0; b < nb; ++b) rot_f(x + b * 128, v + b * 128);
    if (mix) mix5(v);
    for (int i = 0; i < nb * 128; ++i) o[i] = __float2half_rn(v[i]);
}
static uint64_t fnv(uint64_t h, const void * p, size_t n) {
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t *>(p)[i]) * 0x100000001b3ull;
    return h;
}
__global__ static void ref_swiglu_bf16_h_k(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __bfloat162float(g[i]);
    o[i] = __float2half_rn(__fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), __bfloat162float(u[i])));
}

// kb 8: TQT routed experts (type 306 through expert_weight_format: the plain-basis view of the dense TQT layout, G = 128)
static void run(int kb, int rows, int cols, int n, bool per_expert, bool mix = false, int G = 640) {
    const bool tqt = kb == 8 && G == 640;  // kb 8 with G 512 or 768 is FNT8 (types 342, 386)
    if (tqt) G = 128;
    const int experts = 3, topk = 2, nb = G / 128;
    const uint32_t type = tqt ? uint32_t(GGML_TQT) : G == 768 ? GGML_FNT2G768 + uint32_t(kb - 2) : kb < 4 ? (G == 512 ? GGML_FNT2G512 : GGML_FNT2) + uint32_t(kb - 2)
                        : G == 512 && kb == 8 ? uint32_t(GGML_FNT8G512) : (mix ? GGML_FNT4X : G == 512 ? GGML_FNT4G512 : GGML_FNT4) + uint32_t(kb - 4);
    const auto * fmt = expert_weight_format(type);
    require(fmt && fmt->has_expert_matvec() && fmt->has_expert_dedup() && fmt->basis() == Basis::Plain, "FNT format missing");
    if (tqt) require(weight_format(type) != fmt && !weight_format(type)->has_expert_matvec() && weight_format(type)->basis() == Basis::Tq4Rot128 &&
                     gguf_is_trellis(type), "TQT: dense format unchanged, experts through the plain-basis view");
    else require(fmt == weight_format(type) && gguf_is_fnt(type) && gguf_is_trellis(type) && gguf_fnt_kb(type) == kb &&
                 gguf_fnt_group(type) == G && gguf_fnt_mix(type) == mix, "FNT type helpers");
    uint64_t el = 0, by = 0;
    require(gguf_block_layout(type, el, by) && el == uint64_t(G) && by == 2 + uint64_t(nb) * 8 * kb, "FNT block layout");
    std::mt19937 rng(kb * 7919 + cols + n);
    const size_t gb = 2 + size_t(nb) * 8 * kb, ng = size_t(experts) * rows * (cols / G);
    std::vector<char> raw(ng * gb);
    for (size_t g = 0; g < ng; ++g) {
        const float s = 0.01f * float(1 + rng() % 50) * ((rng() & 7) ? 1.f : -1.f);
        const __half h = __float2half_rn(s);
        std::memcpy(raw.data() + g * gb, &h, 2);
        for (size_t j = 2; j < gb; ++j) raw[g * gb + j] = char(rng() & 255);
    }
    std::vector<float> rotv(ng * G), plain(ng * G);
    for (size_t g = 0; g < ng; ++g) {
        oracle_group(reinterpret_cast<const uint8_t *>(raw.data()) + g * gb, kb, rotv.data() + g * G, nb);
        std::memcpy(plain.data() + g * G, rotv.data() + g * G, size_t(G) * 4);
        if (mix) mix5(plain.data() + g * G);  // its own inverse
        for (int b = 0; b < nb; ++b) unrot(plain.data() + g * G + b * 128);
    }
    // CPU dequant (fallback path) = oracle in FP32 (TQT: the dense format's rotated basis)
    std::vector<float> host(ng * G);
    dequantize_host(type, raw.data(), host.data(), int64_t(ng) * G);
    require(std::memcmp(host.data(), (tqt ? rotv : plain).data(), host.size() * 4) == 0, "FNT dequantize_host differs from the oracle");
    std::vector<const void *> owned;
    auto up = [&](const void * h, size_t bytes) -> const void * {
        void * d = nullptr; check(cudaMalloc(&d, bytes)); check(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); owned.push_back(d); return d;
    };
    const Mat m = fmt->load(raw, experts * rows, cols, up, nullptr);
    Dev<__half> dq(ng * G);
    fmt->dequant_h(m, dq.p, nullptr);
    const auto dqh = dq.get(ng * G);
    uint64_t hash = fnv(0xcbf29ce484222325ull, dqh.data(), dqh.size() * 2);
    for (size_t i = 0; i < dqh.size(); ++i)
        { const __half want = __float2half_rn(plain[i]); require(std::memcmp(&dqh[i], &want, 2) == 0, "FNT dequant_h differs from the oracle"); }
    if (tqt) {  // the dense TQT kernels decode the same weights (rotated basis, FP16 products): the oracle is the format
        const auto * dense = weight_format(type);
        const Mat md = dense->load(raw, experts * rows, cols, up, nullptr);
        dense->dequant_h(md, dq.p, nullptr);
        const auto dd = dq.get(ng * G);
        for (size_t i = 0; i < dd.size(); ++i)
            { const __half want = __float2half_rn(rotv[i]); require(std::memcmp(&dd[i], &want, 2) == 0, "dense TQT dequant_h differs from the oracle"); }
    }
    // matvec
    const int A = n * topk, nin = per_expert ? A : n;
    std::vector<int> ids(A);
    for (int a = 0; a < A; ++a) ids[a] = int((a * 5 + 1 + rng() % 2) % experts);
    std::vector<__half> x(size_t(nin) * cols);
    for (auto & v : x) v = __float2half_rn(std::normal_distribution<float>(0.f, 1.f)(rng));
    Dev<int> di(A); di.put(ids);
    Dev<__half> dx(x.size()); dx.put(x);
    Dev<__nv_bfloat16> dy(size_t(A) * rows);
    fmt->expert_matvec(m, dx.p, dy.p, rows, di.p, n, topk, per_expert, nullptr);
    const auto y = dy.get(size_t(A) * rows);
    std::vector<__half> xr(x.size());
    for (size_t i = 0; i < x.size(); i += G) rot_group(x.data() + i, xr.data() + i, mix, nb);
    hash = fnv(hash, y.data(), y.size() * 2);
    double worst = 0, worst_plain = 0;
    for (int a = 0; a < A; ++a)
        for (int r = 0; r < rows; ++r) {
            const size_t row = size_t(ids[a]) * rows + r, in = size_t(per_expert ? a : a / topk) * cols;
            double e = 0, ep = 0, mag = 0;
            for (int j = 0; j < cols; ++j) {
                e += double(rotv[row * cols + j]) * __half2float(xr[in + j]);
                ep += double(plain[row * cols + j]) * __half2float(x[in + j]);
                mag += std::abs(double(rotv[row * cols + j]) * __half2float(xr[in + j]));
            }
            const double got = __bfloat162float(y[size_t(a) * rows + r]);
            worst = std::max(worst, std::abs(got - e) / (mag + 1e-9));
            worst_plain = std::max(worst_plain, std::abs(got - ep) / (mag + 1e-9));
        }
    require(worst < 4e-3, "FNT expert_matvec differs from the rotated double oracle");
    require(worst_plain < 2e-2, "FNT expert_matvec differs from the plain-basis double product");
    // dedup + paired dedup2 / matvec2: groups of distinct experts with their assignments (<= kDedupCols columns each)
    std::vector<char> raw2(ng * gb);
    for (size_t g = 0; g < ng; ++g) {
        const float s = 0.01f * float(1 + rng() % 50) * ((rng() & 7) ? 1.f : -1.f);
        const __half h = __float2half_rn(s);
        std::memcpy(raw2.data() + g * gb, &h, 2);
        for (size_t j = 2; j < gb; ++j) raw2[g * gb + j] = char(rng() & 255);
    }
    const Mat m2 = fmt->load(raw2, experts * rows, cols, up, nullptr);
    {
        Dev<__nv_bfloat16> dy2(size_t(A) * rows);
        fmt->expert_matvec(m2, dx.p, dy2.p, rows, di.p, n, topk, per_expert, nullptr);
        const auto y2_ref = dy2.get(size_t(A) * rows);
        if (!per_expert) {
            Dev<__nv_bfloat16> p2a(size_t(A) * rows), p2b(size_t(A) * rows);
            fmt->expert_matvec2(m, m2, dx.p, p2a.p, p2b.p, rows, di.p, n, topk, nullptr);
            const auto pa = p2a.get(size_t(A) * rows), pb = p2b.get(size_t(A) * rows);
            require(std::memcmp(pa.data(), y.data(), y.size() * 2) == 0 && std::memcmp(pb.data(), y2_ref.data(), y2_ref.size() * 2) == 0,
                    "FNT expert_matvec2 differs from expert_matvec");
        }
        constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
        std::vector<int> dmap;
        for (int e = 0; e < experts; ++e) {
            std::vector<int> as;
            for (int a = 0; a < A; ++a) if (ids[a] == e) as.push_back(a);
            for (size_t i = 0; i < as.size(); i += DC) {
                std::vector<int> g(DS, 0);
                g[0] = e; g[1] = int(std::min<size_t>(DC, as.size() - i));
                for (int c = 0; c < g[1]; ++c) { g[2 + c] = per_expert ? as[i + c] : as[i + c] / topk; g[2 + DC + c] = as[i + c]; }
                dmap.insert(dmap.end(), g.begin(), g.end());
            }
        }
        const int groups = int(dmap.size() / DS);
        Dev<int> dm(dmap.size()); dm.put(dmap);
        Dev<__nv_bfloat16> dd(size_t(A) * rows), ddb(size_t(A) * rows);
        fmt->expert_matvec_dedup(m, dx.p, dd.p, rows, dm.p, groups, nullptr);
        const auto yd = dd.get(size_t(A) * rows);
        hash = fnv(hash, yd.data(), yd.size() * 2);
        require(std::memcmp(yd.data(), y.data(), y.size() * 2) == 0, "FNT dedup differs from expert_matvec");
        cudaMemset(dd.p, 0, size_t(A) * rows * 2);
        fmt->expert_matvec_dedup2(m, m2, dx.p, dd.p, ddb.p, rows, dm.p, groups, nullptr);
        const auto yda = dd.get(size_t(A) * rows), ydb = ddb.get(size_t(A) * rows);
        require(std::memcmp(yda.data(), y.data(), y.size() * 2) == 0 && std::memcmp(ydb.data(), y2_ref.data(), y2_ref.size() * 2) == 0,
                "FNT dedup2 differs from expert_matvec");
        if (fmt->has_expert_matvec_rot()) {
            Dev<__half> dxr_mv(x.size());
            fmt->rot128_rows(dx.p, dxr_mv.p, nin, cols, nullptr);
            Dev<__nv_bfloat16> yr1(size_t(A) * rows), yr2(size_t(A) * rows), ydr(size_t(A) * rows);
            fmt->expert_matvec_rot(m, dxr_mv.p, yr1.p, rows, di.p, n, topk, per_expert, nullptr);
            const auto hr1 = yr1.get(size_t(A) * rows);
            require(std::memcmp(hr1.data(), y.data(), y.size() * 2) == 0, "FNT expert_matvec_rot differs from expert_matvec");
            if (!per_expert) {
                fmt->expert_matvec2_rot(m, m2, dxr_mv.p, yr1.p, yr2.p, rows, di.p, n, topk, nullptr);
                const auto ha = yr1.get(size_t(A) * rows), hb = yr2.get(size_t(A) * rows);
                require(std::memcmp(ha.data(), y.data(), y.size() * 2) == 0 && std::memcmp(hb.data(), y2_ref.data(), y2_ref.size() * 2) == 0,
                        "FNT expert_matvec2_rot differs from expert_matvec");
            }
            fmt->expert_matvec_dedup_rot(m, dxr_mv.p, ydr.p, rows, dm.p, groups, nullptr);
            const auto hdr = ydr.get(size_t(A) * rows);
            require(std::memcmp(hdr.data(), y.data(), y.size() * 2) == 0, "FNT expert_matvec_dedup_rot differs from expert_matvec");
            Dev<__nv_bfloat16> ydra(size_t(A) * rows), ydrb(size_t(A) * rows);
            fmt->expert_matvec_dedup2_rot(m, m2, dxr_mv.p, ydra.p, ydrb.p, rows, dm.p, groups, nullptr);
            const auto hdra = ydra.get(size_t(A) * rows), hdrb = ydrb.get(size_t(A) * rows);
            require(std::memcmp(hdra.data(), y.data(), y.size() * 2) == 0 && std::memcmp(hdrb.data(), y2_ref.data(), y2_ref.size() * 2) == 0,
                    "FNT expert_matvec_dedup2_rot differs from expert_matvec");
            // swiglu_bf16_h_rot128 == ref_swiglu_bf16_h_k + rot128_rows (bit-exact)
            if (rows % 128 == 0) {
                const size_t nel = size_t(A) * rows;
                Dev<__half> ax_plain(nel), ax_ref(nel), ax_fus(nel);
                ref_swiglu_bf16_h_k<<<unsigned((nel + 255) / 256), 256>>>(dy.p, dy2.p, ax_plain.p, int64_t(nel));
                fmt->rot128_rows(ax_plain.p, ax_ref.p, A, rows, nullptr);
                fmt->swiglu_bf16_h_rot128(dy.p, dy2.p, ax_fus.p, A, rows, nullptr);
                const auto href = ax_ref.get(nel), hfus = ax_fus.get(nel);
                require(std::memcmp(href.data(), hfus.data(), nel * 2) == 0, "FNT swiglu_bf16_h_rot128 differs from swiglu + rot128_rows");
            }
        }
        if (!per_expert) {
            Dev<__nv_bfloat16> ya(size_t(A) * rows), yb(size_t(A) * rows);
            fmt->expert_matvec2(m, m, dx.p, ya.p, yb.p, rows, di.p, n, topk, nullptr);
            const auto ha = ya.get(size_t(A) * rows), hb = yb.get(size_t(A) * rows);
            require(std::memcmp(ha.data(), y.data(), y.size() * 2) == 0 && std::memcmp(hb.data(), y.data(), y.size() * 2) == 0,
                    "FNT expert_matvec2 differs from expert_matvec");
        }
    }
    // grouped (prefill)
    {
        const int capacity = A;
        std::vector<int> counts(experts, 0), groups(size_t(experts) * capacity, 0);
        for (int a = 0; a < A; ++a) groups[size_t(ids[a]) * capacity + counts[ids[a]]++] = a;
        Dev<int> dc(counts.size()), dg(groups.size()); dc.put(counts); dg.put(groups);
        Dev<__nv_bfloat16> yg(size_t(A) * rows);
        require(fmt->expert_gemm(m, dx.p, yg.p, rows, dc.p, dg.p, capacity, experts, topk, per_expert, nullptr), "FNT expert_gemm");
        const auto g = yg.get(size_t(A) * rows);
        hash = fnv(hash, g.data(), g.size() * 2);
        if (tqllm::has_mma_m16n8()) {
            require(std::memcmp(g.data(), y.data(), y.size() * 2) == 0, "FNT grouped differs from expert_matvec");
        } else {
            double num = 0., den = 0.;
            for (size_t i = 0; i < g.size(); ++i) {
                const double a = __bfloat162float(g[i]), b = __bfloat162float(y[i]);
                num += (a - b) * (a - b); den += b * b;
            }
            require(std::sqrt(num / std::max(den, 1e-18)) < 5e-3, "FNT grouped differs from expert_matvec on Volta");
        }
        if (fmt->has_expert_gemm_rot()) {
            Dev<__half> dxr(x.size());
            Dev<__nv_bfloat16> ygr(size_t(A) * rows);
            fmt->rot128_rows(dx.p, dxr.p, nin, cols, nullptr);
            require(fmt->expert_gemm_rot(m, dxr.p, ygr.p, rows, dc.p, dg.p, capacity, experts, topk, per_expert, nullptr), "FNT expert_gemm_rot");
            const auto gr = ygr.get(size_t(A) * rows);
            if (tqllm::has_mma_m16n8()) {
                require(std::memcmp(gr.data(), y.data(), y.size() * 2) == 0, "FNT grouped_rot differs from expert_matvec");
                if (!per_expert) {
                    Dev<__nv_bfloat16> ygr2(size_t(A) * rows);
                    Dev<__half> ax_ref(size_t(A) * rows), ax_fus(size_t(A) * rows);
                    require(fmt->expert_gemm_rot(m2, dxr.p, ygr2.p, rows, dc.p, dg.p, capacity, experts, topk, false, nullptr), "FNT expert_gemm_rot (up)");
                    const int64_t nel = int64_t(A) * rows;
                    ref_swiglu_bf16_h_k<<<unsigned((nel + 255) / 256), 256>>>(ygr.p, ygr2.p, ax_ref.p, nel);
                    require(fmt->expert_gemm_gateup_rot(m, m2, dxr.p, ax_fus.p, rows, dc.p, dg.p, capacity, experts, topk, nullptr), "FNT expert_gemm_gateup_rot");
                    const auto hr = ax_ref.get(size_t(nel)), hf = ax_fus.get(size_t(nel));
                    require(std::memcmp(hr.data(), hf.data(), size_t(nel) * 2) == 0, "FNT expert_gemm_gateup_rot differs from 2x gemm_rot + SwiGLU");
                }
            } else {
                double num = 0., den = 0.;
                for (size_t i = 0; i < gr.size(); ++i) {
                    const double a = __bfloat162float(gr[i]), b = __bfloat162float(y[i]);
                    num += (a - b) * (a - b); den += b * b;
                }
                require(std::sqrt(num / std::max(den, 1e-18)) < 5e-3, "FNT grouped_rot differs from expert_matvec on Volta");
            }
        }
    }
    // plain matvec of expert 0 (F32) = expert_matvec on assignment rows with id 0, per_expert inputs
    if (per_expert) {
        Mat m0 = m; m0.rows = rows;
        Dev<float> yf(size_t(nin) * rows);
        fmt->matvec_f32(m0, dx.p, yf.p, nin, nullptr);
        const auto f = yf.get(size_t(nin) * rows);
        hash = fnv(hash, f.data(), f.size() * 4);
        for (int a = 0; a < A; ++a)
            if (ids[a] == 0)
                for (int r = 0; r < rows; ++r)
                {
                    const __nv_bfloat16 b = __float2bfloat16_rn(f[size_t(a) * rows + r]);
                    require(std::memcmp(&b, &y[size_t(a) * rows + r], 2) == 0, "FNT matvec_f32 differs from expert_matvec");
                }
    }
    // the decode split path (fn_layer_forward.cpp, host maps): the hits run first with the misses' ids set to -1, then the
    // misses with the hits' ids set to -1, into the same output. An id of -1 writes nothing (the u4h kernels' rule), so the
    // two launches give expert_matvec's rows bit for bit (a -1 that wrote NaN put NaN into every hit row of a one-row
    // step with both hits and misses).
    for (int mask = 1; mask < (1 << std::min(A, 4)); ++mask) {
        std::vector<int> hit(ids), miss(ids);
        for (int a = 0; a < A; ++a) ((mask >> (a % 4)) & 1 ? miss : hit)[a] = -1;
        Dev<int> dh(A), dm(A); dh.put(hit); dm.put(miss);
        Dev<__nv_bfloat16> ys(size_t(A) * rows);
        const std::vector<__nv_bfloat16> fill(size_t(A) * rows, __float2bfloat16(-123.f));
        ys.put(fill);
        fmt->expert_matvec(m, dx.p, ys.p, rows, dh.p, n, topk, per_expert, nullptr);
        const auto part = ys.get(size_t(A) * rows);
        for (int a = 0; a < A; ++a)
            if (hit[a] < 0)
                for (int r = 0; r < rows; ++r)
                    require(std::memcmp(&part[size_t(a) * rows + r], &fill[0], 2) == 0, "FNT expert_matvec wrote an assignment with id -1");
        fmt->expert_matvec(m, dx.p, ys.p, rows, dm.p, n, topk, per_expert, nullptr);
        require(std::memcmp(ys.get(size_t(A) * rows).data(), y.data(), y.size() * 2) == 0,
                "FNT hit + miss launches (ids -1 for the other part) differ from one expert_matvec");
        if (fmt->has_expert_matvec_rot()) {
            Dev<__half> dxr_hm(x.size());
            fmt->rot128_rows(dx.p, dxr_hm.p, nin, cols, nullptr);
            ys.put(fill);
            fmt->expert_matvec_rot(m, dxr_hm.p, ys.p, rows, dh.p, n, topk, per_expert, nullptr);
            const auto part_r = ys.get(size_t(A) * rows);
            for (int a = 0; a < A; ++a)
                if (hit[a] < 0)
                    for (int r = 0; r < rows; ++r)
                        require(std::memcmp(&part_r[size_t(a) * rows + r], &fill[0], 2) == 0, "FNT expert_matvec_rot wrote an assignment with id -1");
            fmt->expert_matvec_rot(m, dxr_hm.p, ys.p, rows, dm.p, n, topk, per_expert, nullptr);
            require(std::memcmp(ys.get(size_t(A) * rows).data(), y.data(), y.size() * 2) == 0,
                    "FNT hit + miss expert_matvec_rot differ from one expert_matvec");
        }
    }
    // invalid id -> NaN
    ids[0] = experts; di.put(ids);
    fmt->expert_matvec(m, dx.p, dy.p, rows, di.p, n, topk, per_expert, nullptr);
    require(std::isnan(__bfloat162float(dy.get(1)[0])), "FNT invalid expert id did not fail closed");
    check(cudaDeviceSynchronize());
    for (auto * p : owned) cudaFree(const_cast<void *>(p));
    std::printf("%s%d%s/%d rows %d cols %d n %d per_expert %d: ok (rel err vs oracle %.2e, vs plain %.2e) bits %016llx\n", tqt ? "TQT" : "FNT", kb, mix ? "X" : "", G,
                rows, cols, n, int(per_expert), worst, worst_plain, (unsigned long long)hash);
}

// The prompt kernels of 768-weight groups on a GPU whose limit is exactly what they need: the staged inputs (48 KB rotated,
// 48.5 KB plain) plus their own 256 bytes of token lists. One byte less is refused by name. Runs before any other launch of
// these kernels: the opt-in is kept per kernel.
static void smem_edge_768() {
    if (!tqllm::has_mma_m16n8()) return;
    const uint32_t type = GGML_FNT2G768 + 2;
    const auto * fmt = expert_weight_format(type);
    const int rows = 128, cols = 768;
    std::vector<const void *> owned;
    auto up = [&](const void * h, size_t bytes) -> const void * {
        void * d = nullptr; check(cudaMalloc(&d, bytes)); check(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); owned.push_back(d); return d;
    };
    const Mat m = fmt->load(std::vector<char>(size_t(rows) * (2 + 6 * 8 * 4), 0), rows, cols, up, nullptr);
    Dev<__half> x(cols), ax(rows); x.put(std::vector<__half>(cols, __float2half_rn(1.f)));
    Dev<__nv_bfloat16> y(rows);
    Dev<int> counts(1), groups(1); counts.put({1}); groups.put({0});
    struct Limit { size_t & v = tqllm_dev::smem_optin_override(); ~Limit() { v = 0; } } limit;
    auto edge = [&](const char * name, size_t need, auto && launch) {
        for (size_t bytes : {need - 1, need}) {
            limit.v = bytes;
            bool named = false;
            try { launch(); } catch (const std::runtime_error &) { named = true; }
            const cudaError_t e = cudaGetLastError();
            check(cudaDeviceSynchronize());
            if (named != (bytes < need) || e != cudaSuccess)
                throw std::runtime_error(std::string(name) + " with a limit of " + std::to_string(bytes) + " bytes: " +
                                         (named ? "refused" : cudaGetErrorString(e)));
        }
    };
    edge("768 rotated GEMM", 49408, [&] { fmt->expert_gemm_rot(m, x.p, y.p, rows, counts.p, groups.p, 1, 1, 1, false, nullptr); });
    edge("768 gate+up GEMM", 49408, [&] { fmt->expert_gemm_gateup_rot(m, m, x.p, ax.p, rows, counts.p, groups.p, 1, 1, 1, nullptr); });
    edge("768 plain GEMM", 49920, [&] { fmt->expert_gemm(m, x.p, y.p, rows, counts.p, groups.p, 1, 1, 1, false, nullptr); });
    for (auto * p : owned) cudaFree(const_cast<void *>(p));
    std::printf("768-weight groups at the shared memory limit: ok\n");
}

int main() {
    try {
        smem_edge_768();
        for (int kb = 2; kb <= 7; ++kb) {
            run(kb, 70, 2560, 3, false);
            run(kb, 130, 640, 2, true);
        }
        run(5, 640, 2560, 1, false);  // one row (decode without drafts): the split path's hit / miss launches
        run(6, 2560, 640, 1, true);
        run(5, 640, 2560, 9, false);
        run(6, 640, 2560, 60, false);  // > 32 tokens per expert: two prefill GEMM chunks
        run(7, 2560, 640, 40, true);
        for (int kb = 4; kb <= 7; ++kb) {  // FNT-kX (group-mixed basis)
            run(kb, 70, 2560, 3, false, true);
            run(kb, 130, 640, 2, true, true);
        }
        run(6, 640, 2560, 60, false, true);
        run(5, 2560, 640, 40, true, true);
        for (int kb = 2; kb <= 8; ++kb) {  // 512-weight groups (k = 8: type 342, k = 2 / 3: 343 / 344): Qwen4-35B-A3B gate / up (2048 cols) and down (512 cols)
            run(kb, 70, 2048, 3, false, false, 512);
            run(kb, 130, 512, 2, true, false, 512);
        }
        run(5, 512, 2048, 1, false, false, 512);
        run(6, 2048, 512, 1, true, false, 512);
        run(6, 512, 2048, 60, false, false, 512);
        run(7, 2048, 512, 40, true, false, 512);
        run(4, 64, 1536, 5, false, false, 512);  // 3 groups: one k-part
        for (int kb = 2; kb <= 3; ++kb) {  // one row (split path), then > 32-token prefill chunks
            run(kb, 512, 2048, 1, false, false, 512);
            run(kb, 512, 2048, 60, false, false, 512);
            run(kb, 2048, 512, 40, true, false, 512);
        }
        run(8, 512, 2048, 60, false, false, 512);  // k = 8: > 32-token prefill chunks, split path
        run(8, 2048, 512, 40, true, false, 512);
        for (int kb = 2; kb <= 8; ++kb) {  // 768-weight groups: one group a row (one k-part), then two and four (2 and 4 k-parts)
            run(kb, 130, 768, 2, true, false, 768);
            run(kb, 70, 1536, 3, false, false, 768);
            run(kb, 40, 3072, 3, false, false, 768);
            run(kb, 4096, 768, 1, false, false, 768);
            run(kb, 640, 768, 60, false, false, 768);  // > 32 tokens per expert: 48 KB of staged inputs a block
        }
        // TQT experts (type 306, kb 8, a scale per 128): Qwen4-35B-A3B shapes, then 5 and 20 blocks (Flash-Next widths)
        run(8, 70, 2048, 3, false);
        run(8, 70, 2048, 5, false);
        run(8, 70, 2048, 8, false);
        run(5, 512, 2048, 8, false, false, 512);
        run(8, 130, 512, 2, true);
        run(8, 512, 2048, 1, false);
        run(8, 2048, 512, 1, true);
        run(8, 512, 2048, 60, false);
        run(8, 2048, 512, 40, true);
        run(8, 64, 640, 4, false);
        run(8, 40, 2560, 3, true);
        std::printf("fnt_format: all passed\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fnt_format FAILED: %s\n", e.what());
        return 1;
    }
}
