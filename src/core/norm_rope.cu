// Norm / RoPE: q / k RMS norm with the rotary embedding (per element, from a per-token table, or from the shared
// position table fn_rope_positions), and an image prompt's M-RoPE table that replaces the shared one (fn_set_rope_override).
#include "norm_rope.cuh"
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace tqllm_cuda {
namespace {
__global__ void fn_norm_rope_k(const float * x, const float * weight, float * out,
                               int heads, int dim, int pos, int rotary, float theta, float eps, int input_heads) {
    const int row = blockIdx.x, head = row % heads, token = row / heads, lane = threadIdx.x;
    const float * src = x + (int64_t(token) * heads + head) * dim * input_heads;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float v = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const int pair = d % half;
            const double angle = double(pos + token) / pow(double(theta), double(2 * pair) / rotary);
            const float cosine = float(cos(angle)), sine = float(sin(angle));
            const float other = __fmul_rn(__fmul_rn(src[d < half ? d + half : d - half], inv), weight[d < half ? d + half : d - half]);
            v = d < half ? v * cosine - other * sine : v * cosine + other * sine;
        }
        out[int64_t(row) * dim + d] = v;
    }
}
// fn_norm_rope_k's cosine / sine per (token, pair) once (the same double expressions, so the same floats), and the norm
// with 8 rows per block reading them: bit-identical, without the per-head FP64 pow / cos / sin (GB10: FP64 at 1/64 rate)
__global__ void fn_rope_table_k(float2 * tab, int n, int pos, int rotary, float theta) {
    const int half = rotary / 2, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * half) return;
    const int token = i / half, pair = i % half;
    const double angle = double(pos + token) / pow(double(theta), double(2 * pair) / rotary);
    tab[i] = make_float2(float(cos(angle)), float(sin(angle)));
}
__global__ void fn_norm_rope_tab_k(const float * x, const float * weight, float * out, const float2 * tab,
                                   int rows, int heads, int dim, int rotary, float eps, int input_heads) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int head = row % heads, token = row / heads;
    const float * src = x + (int64_t(token) * heads + head) * dim * input_heads;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float v = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const float2 cs = tab[int64_t(token) * half + d % half];
            const float cosine = cs.x, sine = cs.y;
            const float other = __fmul_rn(__fmul_rn(src[d < half ? d + half : d - half], inv), weight[d < half ? d + half : d - half]);
            v = d < half ? v * cosine - other * sine : v * cosine + other * sine;
        }
        out[int64_t(row) * dim + d] = v;
    }
}
} // namespace
static bool g_rope_positions = true;
void fn_set_rope_positions(bool on) { g_rope_positions = on; }
__global__ void fn_rope_table_mrope_k(float2 * tab, int64_t positions, const int * mpos, int npos, int rdelta, int rotary,
                                      float theta, int sec_h, int sec_w) {
    const int half = rotary / 2; const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= positions * half) return;
    const int64_t c = i / half; const int pair = int(i % half);
    int64_t p = c - rdelta;
    if (c < npos) {
        const int * m = mpos + 3 * c;
        p = pair % 3 == 1 && pair < 3 * sec_h ? m[1] : pair % 3 == 2 && pair < 3 * sec_w ? m[2] : m[0];
    }
    const double angle = double(p) / pow(double(theta), double(2 * pair) / rotary);
    tab[i] = make_float2(float(cos(angle)), float(sin(angle)));
}
void fn_rope_table_mrope(float2 * table, int64_t positions, const int * mpos, int npos, int rdelta, int rot, float theta,
                         int sec_h, int sec_w, cudaStream_t s) {
    if (!table || positions <= 0 || npos < 0 || (npos && !mpos) || rot < 2 || rot % 2 || !std::isfinite(theta) || theta <= 0.f ||
        positions * (rot / 2) > std::numeric_limits<int>::max() * int64_t(256))
        throw std::invalid_argument("Flash-Next M-RoPE table: invalid shape or pointer");
    fn_rope_table_mrope_k<<<unsigned((positions * (rot / 2) + 255) / 256), 256, 0, s>>>(table, positions, mpos, npos, rdelta, rot, theta, sec_h, sec_w);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("M-RoPE table: launch failed: ") + cudaGetErrorString(e));
}
namespace { struct RopeOverride { const float2 * tab = nullptr; int64_t positions = 0; int rot = 0; float theta = 0.f; } g_rope_override; }
void fn_set_rope_override(const float2 * table, int64_t positions, int rot, float theta) {
    g_rope_override = table ? RopeOverride{table, positions, rot, theta} : RopeOverride{};
}
bool fn_rope_override_on() { return g_rope_override.tab != nullptr; }
// the override table for (rot, theta) covering positions [0, last], or nullptr when none is set
static const float2 * rope_override(int64_t last, int rot, float theta) {
    const auto & o = g_rope_override;
    if (!o.tab) return nullptr;
    if (rot != o.rot || theta != o.theta) throw std::runtime_error("image prompt: a RoPE of another rotary / theta than its M-RoPE table");
    if (last < 0 || last >= o.positions) throw std::runtime_error("image prompt: position past its M-RoPE table");
    return o.tab;
}
// decode / verify blocks read their cosine / sine here instead of an FP64 pow / cos / sin per element (14-18 us per call on
// GB10, FP64 at 1/64 rate; 36 calls per Flash-Next decode step); 8 bytes x rotary / 2 per position (128K positions: 32 MB
// at rotary 64), grown to at least twice its size when a position outside a capture passes its end
const float2 * fn_rope_positions(int64_t last, int rot, float theta, cudaStream_t s) {
    if (const float2 * o = rope_override(last, rot, theta)) return o;
    if (!g_rope_positions || last < 0 || rot < 2 || rot % 2 || !std::isfinite(theta) || theta <= 0.f) return nullptr;
    struct Table { float2 * p = nullptr; int64_t positions = 0; };
    static std::mutex mu; static std::map<std::tuple<int, int, float>, Table> tables;
    int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    const std::lock_guard<std::mutex> lock(mu);
    Table & t = tables[{dev, rot, theta}];
    if (last < t.positions) return t.p;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { cudaGetLastError(); return nullptr; }
    const int half = rot / 2;
    constexpr int64_t kStep = 8192;
    const int64_t want = (std::max(last + 1, 2 * t.positions) + kStep - 1) / kStep * kStep;
    if (want * half > std::numeric_limits<int>::max()) return nullptr;
    float2 * p = nullptr;
    if (cudaMalloc(&p, size_t(want) * half * sizeof(float2)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    fn_rope_table_k<<<unsigned((want * half + 255) / 256), 256, 0, s>>>(p, int(want), 0, rot, theta);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        (void) cudaFree(p);
        throw std::runtime_error(std::string("RoPE position table: launch failed: ") + cudaGetErrorString(e));
    }
    if (t.p) { cudaDeviceSynchronize(); cudaFree(t.p); }
    t.p = p; t.positions = want;
    return p;
}
void fn_norm_rope(const float * x, const float * weight, float * out, int heads, int dim,
                  int n, int pos, int rot, float theta, float eps, bool interleaved, cudaStream_t s) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n ||
        pos < 0 || int64_t(pos) + n > std::numeric_limits<int>::max() || rot < 2 || rot > dim || rot % 2 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(eps) || eps <= 0.f || !x || !weight || !out || out == x || out == weight)
        throw std::invalid_argument("Flash-Next norm/RoPE: invalid shape, position, pointer or epsilon");
    if (const float2 * o = rope_override(int64_t(pos) + n - 1, rot, theta)) {  // an image prompt's M-RoPE table
        const int rows = heads * n;
        fn_norm_rope_tab_k<<<(rows + 7) / 8, 256, 0, s>>>(x, weight, out, o + size_t(pos) * (rot / 2), rows, heads, dim, rot, eps, interleaved ? 2 : 1);
        return;
    }
    if (n >= 64) {  // prefill blocks: the angle table once per token
        const int half = rot / 2; float2 * tab = nullptr;
        if (cudaMallocAsync(reinterpret_cast<void **>(&tab), size_t(n) * half * sizeof(float2), s) == cudaSuccess) {
            fn_rope_table_k<<<(n * half + 255) / 256, 256, 0, s>>>(tab, n, pos, rot, theta);
            const int rows = heads * n;
            fn_norm_rope_tab_k<<<(rows + 7) / 8, 256, 0, s>>>(x, weight, out, tab, rows, heads, dim, rot, eps, interleaved ? 2 : 1);
            cudaFreeAsync(tab, s);
            return;
        }
        cudaGetLastError();
    } else if (const float2 * tab = fn_rope_positions(int64_t(pos) + n - 1, rot, theta, s)) {
        const int rows = heads * n;
        fn_norm_rope_tab_k<<<(rows + 7) / 8, 256, 0, s>>>(x, weight, out, tab + size_t(pos) * (rot / 2), rows, heads, dim, rot, eps, interleaved ? 2 : 1);
        return;
    }
    fn_norm_rope_k<<<heads * n, 32, 0, s>>>(x, weight, out, heads, dim, pos, rot, theta, eps, interleaved ? 2 : 1);
}
void fn_norm_rope_table(const float * x, const float * weight, float * out, const float2 * table, int heads, int dim, int n,
                        int rot, float eps, bool interleaved, cudaStream_t s) {
    if (heads <= 0 || dim <= 0 || n <= 0 || int64_t(heads) * dim > std::numeric_limits<int>::max() / n || rot < 2 || rot > dim || rot % 2 ||
        !std::isfinite(eps) || eps <= 0.f || !x || !weight || !out || !table || out == x || out == weight)
        throw std::invalid_argument("Flash-Next norm/RoPE (table): invalid shape, pointer or epsilon");
    const int rows = heads * n;
    fn_norm_rope_tab_k<<<(rows + 7) / 8, 256, 0, s>>>(x, weight, out, table, rows, heads, dim, rot, eps, interleaved ? 2 : 1);
}
} // namespace tqllm_cuda
