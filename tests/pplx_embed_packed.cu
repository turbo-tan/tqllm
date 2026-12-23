// Packed and fused embedding kernels: unit tests against the per-segment reference kernels (no GGUF needed),
// plus optional live packed-vs-single model check when TQLLM_PPLX_GGUF is set.
#include "formats/weight/quant_kernels.cuh"
#include "attn_route.hpp"
#include "common.cuh"
#include "device_caps.hpp"
#include "models/qwen/qwen35/pplx_embed.hpp"
#include "kv_dense.cuh"
#include "models/qwen/qwen35/qwen35_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char * what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

double vec_cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
    }
    return ab / std::sqrt(aa * bb + 1e-30);
}

void test_q8_vec() {
    const int rows = 128, cols = 4096, nb = rows * cols / 32;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> q8(size_t(nb) * 34);
    for (int b = 0; b < nb; ++b) {
        const __half d = __float2half_rn(std::ldexp(0.5f + 0.5f * std::fabs(nd(rng)), -int(rng() % 20)));
        std::memcpy(&q8[size_t(b) * 34], &d, 2);
        for (int i = 0; i < 32; ++i) q8[size_t(b) * 34 + 2 + i] = uint8_t(int8_t(int(rng() % 255) - 127));
    }
    std::vector<uint32_t> idx(rows);
    for (int i = 0; i < rows; ++i) idx[i] = uint32_t(i);
    void *dq8, *didx, *da, *db;
    const size_t n = size_t(rows) * cols;
    cudaMalloc(&dq8, q8.size()); cudaMalloc(&didx, idx.size() * 4);
    cudaMalloc(&da, n * 2); cudaMalloc(&db, n * 2);
    cudaMemcpy(dq8, q8.data(), q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice);
    tqllm_cuda::embed_multi_q8_0(dq8, static_cast<const uint32_t *>(didx), rows, static_cast<__nv_bfloat16 *>(da), cols, nullptr);
    tqllm::pplx_q8_0_to_bf16_vec(dq8, rows, cols, db);
    cudaDeviceSynchronize();
    std::vector<uint16_t> a(n), b(n);
    cudaMemcpy(a.data(), da, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), db, n * 2, cudaMemcpyDeviceToHost);
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i) diff += a[i] != b[i];
    std::printf("q8_0_to_bf16_vec: %zu diffs / %zu\n", diff, n);
    check(diff == 0, "q8_0_to_bf16_vec bit-identical to embed_multi_q8_0");
    for (void * p : {dq8, didx, da, db}) cudaFree(p);
}

void test_add_rms() {
    const int rows = 37, cols = 4096;
    const float eps = 1e-6f;
    std::mt19937 rng(13);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__nv_bfloat16> hx(size_t(rows) * cols), hy(size_t(rows) * cols);
    std::vector<float> hw(cols);
    for (auto & v : hx) v = __float2bfloat16_rn(nd(rng));
    for (auto & v : hy) v = __float2bfloat16_rn(nd(rng));
    for (auto & v : hw) v = 1.f + 0.1f * nd(rng);
    // CPU reference with exact BF16 residual rounding
    std::vector<float> ref_x(size_t(rows) * cols), ref_h(size_t(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int c = 0; c < cols; ++c) {
            const __nv_bfloat16 s = __float2bfloat16_rn(__bfloat162float(hx[size_t(r) * cols + c]) + __bfloat162float(hy[size_t(r) * cols + c]));
            const float sf = __bfloat162float(s);
            ref_x[size_t(r) * cols + c] = sf;
            ss += double(sf) * sf;
        }
        const float inv = 1.f / std::sqrt(float(ss / cols) + eps);
        for (int c = 0; c < cols; ++c)
            ref_h[size_t(r) * cols + c] = __bfloat162float(__float2bfloat16_rn(ref_x[size_t(r) * cols + c] * inv * hw[c]));
    }
    __nv_bfloat16 *dx, *dy, *dh;
    float *dw;
    const size_t n = size_t(rows) * cols;
    cudaMalloc(&dx, n * 2); cudaMalloc(&dy, n * 2); cudaMalloc(&dh, n * 2); cudaMalloc(&dw, cols * 4);
    cudaMemcpy(dx, hx.data(), n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, hy.data(), n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), cols * 4, cudaMemcpyHostToDevice);
    tqllm::pplx_add_rms_bf16(dx, dy, dw, dh, rows, cols, eps);
    cudaDeviceSynchronize();
    std::vector<__nv_bfloat16> gx(n), gh(n);
    cudaMemcpy(gx.data(), dx, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(gh.data(), dh, n * 2, cudaMemcpyDeviceToHost);
    std::vector<float> f_gx(n), f_gh(n);
    for (size_t i = 0; i < n; ++i) { f_gx[i] = __bfloat162float(gx[i]); f_gh[i] = __bfloat162float(gh[i]); }
    const double cx = vec_cosine(f_gx, ref_x), ch = vec_cosine(f_gh, ref_h);
    std::printf("add_rms_bf16: cos_x=%.8f cos_h=%.8f\n", cx, ch);
    check(cx >= 0.9999999 && ch >= 0.999999, "add_rms_bf16 matches exact BF16 residual + rmsnorm");
    cudaFree(dx); cudaFree(dy); cudaFree(dh); cudaFree(dw);
}

void test_conv_and_gdn_varlen(bool tiled) {
    const int kh = 4, vh = 8, dk = 128, dv = 128;
    const int C = 2 * kh * dk + vh * dv, V = vh * dv, R = C + V + 2 * vh;
    const std::vector<int> lens = {1, 7, 32, 33, 64, 95, 210};
    std::vector<int> cu{0}, pos;
    for (int l : lens) {
        cu.push_back(cu.back() + l);
        for (int k = 0; k < l; ++k) pos.push_back(k);
    }
    const int T = cu.back(), nsegs = int(lens.size());
    std::mt19937 rng(tiled ? 42 : 41);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<__nv_bfloat16> hbig(size_t(T) * R);
    for (auto & v : hbig) v = __float2bfloat16_rn(nd(rng));
    std::vector<float> hconv(size_t(C) * 4), hna(vh), hdt(vh);
    for (auto & v : hconv) v = nd(rng) * 0.3f;
    for (auto & v : hna) v = -std::exp(-2.f + nd(rng));
    for (auto & v : hdt) v = nd(rng) * 0.5f;

    __nv_bfloat16 *dbig, *dcv_ref, *dcv_var, *dgy_ref, *dgy_var, *dcz, *dcs;
    float *dconv, *dna, *ddt, *dgz, *dgs;
    int *dpos, *dcu;
    cudaMalloc(&dbig, hbig.size() * 2);
    cudaMalloc(&dcv_ref, size_t(T) * C * 2); cudaMalloc(&dcv_var, size_t(T) * C * 2);
    cudaMalloc(&dgy_ref, size_t(T) * V * 2); cudaMalloc(&dgy_var, size_t(T) * V * 2);
    cudaMalloc(&dcz, size_t(3) * C * 2); cudaMalloc(&dcs, size_t(3) * C * 2);
    cudaMalloc(&dconv, hconv.size() * 4); cudaMalloc(&dna, vh * 4); cudaMalloc(&ddt, vh * 4);
    cudaMalloc(&dgz, size_t(vh) * dk * dv * 4); cudaMalloc(&dgs, size_t(vh) * dk * dv * 4);
    cudaMalloc(&dpos, pos.size() * 4); cudaMalloc(&dcu, cu.size() * 4);
    cudaMemcpy(dbig, hbig.data(), hbig.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dconv, hconv.data(), hconv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dna, hna.data(), vh * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), vh * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dpos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dcu, cu.data(), cu.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dcz, 0, size_t(3) * C * 2);
    cudaMemset(dgz, 0, size_t(vh) * dk * dv * 4);

    // Reference: per-segment conv_multi + gdn_multi
    for (int i = 0; i < nsegs; ++i) {
        const size_t o = size_t(cu[i]);
        const int n = lens[i];
        tqllm_cuda::conv_multi(dbig + o * R, R, n, dcz, dcs, dconv, dcv_ref + o * C, C, 0);
        tqllm_cuda::gdn_multi(dcv_ref + o * C, n, dbig + o * R + C + V, dbig + o * R + C + V + vh, R, dna, ddt,
                              dgz, dgs, dgy_ref + o * V, kh, vh, dk, dv, tiled, 0);
    }
    // New packed varlen conv + chunked WY GDN
    tqllm::pplx_conv_varlen_bf16(dbig, R, T, dpos, dconv, dcv_var, C);
    tqllm::pplx_gdn_chunked_varlen(dcv_var, dbig + C + V, dbig + C + V + vh, R, dna, ddt, dcu, nsegs, dgy_var, kh, vh, dk, dv, tiled);
    const cudaError_t err = cudaDeviceSynchronize();
    check(err == cudaSuccess, "conv_varlen + gdn_chunked_varlen CUDA sync");

    // Check conv bit-identical
    std::vector<uint16_t> cv_a(size_t(T) * C), cv_b(size_t(T) * C);
    cudaMemcpy(cv_a.data(), dcv_ref, cv_a.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(cv_b.data(), dcv_var, cv_b.size() * 2, cudaMemcpyDeviceToHost);
    size_t cdiff = 0;
    for (size_t i = 0; i < cv_a.size(); ++i) cdiff += cv_a[i] != cv_b[i];
    std::printf("conv_varlen (tiled=%d): %zu diffs / %zu\n", int(tiled), cdiff, cv_a.size());
    check(cdiff == 0, "conv_varlen_bf16 bit-identical to per-segment conv_multi");

    // Check GDN per-segment cosine >= 0.99999
    std::vector<__nv_bfloat16> gy_a(size_t(T) * V), gy_b(size_t(T) * V);
    cudaMemcpy(gy_a.data(), dgy_ref, gy_a.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(gy_b.data(), dgy_var, gy_b.size() * 2, cudaMemcpyDeviceToHost);
    double min_cos = 1.0;
    float max_abs = 0.f;
    for (int i = 0; i < nsegs; ++i) {
        const size_t b0 = size_t(cu[i]) * V, len = size_t(lens[i]) * V;
        std::vector<float> fa(len), fb(len);
        for (size_t k = 0; k < len; ++k) {
            fa[k] = __bfloat162float(gy_a[b0 + k]);
            fb[k] = __bfloat162float(gy_b[b0 + k]);
            max_abs = std::max(max_abs, std::fabs(fa[k] - fb[k]));
        }
        min_cos = std::min(min_cos, vec_cosine(fa, fb));
    }
    std::printf("gdn_chunked_varlen (tiled=%d): min_seg_cos=%.8f max_abs=%.6f\n", int(tiled), min_cos, max_abs);
    check(min_cos >= 0.99998, "gdn_chunked_varlen matches per-segment gdn_multi");

    for (void * p : {static_cast<void *>(dbig), static_cast<void *>(dcv_ref), static_cast<void *>(dcv_var),
                     static_cast<void *>(dgy_ref), static_cast<void *>(dgy_var), static_cast<void *>(dcz),
                     static_cast<void *>(dcs), static_cast<void *>(dconv), static_cast<void *>(dna),
                     static_cast<void *>(ddt), static_cast<void *>(dgz), static_cast<void *>(dgs),
                     static_cast<void *>(dpos), static_cast<void *>(dcu)})
        cudaFree(p);
}

// Varlen (packed, strided V) against per-segment attention_mq256_prefill_bidir, bit for bit, on the device's route and
// on the routes of smaller GPUs: a 96 KB shared-memory limit (V100, fewer warps per block; 99 KB before 3.4 failed to
// launch) and the Volta kernels (forced on newer GPUs; before 3.4 varlen ran the sm_80 kernel there, a trap on a V100).
void test_bidir_attn_varlen() {
    const int nh = 16, nkv = 4, hd = 256, qd = nh * hd, kd = nkv * hd, R = 2 * qd + 2 * kd;
    const std::vector<int> lens = {1, 13, 35, 64, 150};
    std::vector<int> cu{0};
    const int g = nh / nkv;
    for (int l : lens) cu.push_back(cu.back() + l);
    const int T = cu.back();
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 0.4f);
    std::vector<__nv_bfloat16> hq(size_t(T) * qd), hk(size_t(T) * kd), hbig(size_t(T) * R), hv(size_t(T) * kd);
    for (auto & x : hq) x = __float2bfloat16_rn(nd(rng));
    for (auto & x : hk) x = __float2bfloat16_rn(nd(rng));
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < kd; ++c) {
            const __nv_bfloat16 val = __float2bfloat16_rn(nd(rng));
            hv[size_t(t) * kd + c] = val;
            hbig[size_t(t) * R + 2 * qd + kd + c] = val;
        }
    __nv_bfloat16 *dq, *dk, *dv, *dbig, *dy_ref, *dy_var;
    int *done;
    tqllm_cuda::BidirAttnTile *dtiles;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2); cudaMalloc(&dv, hv.size() * 2);
    cudaMalloc(&dbig, hbig.size() * 2); cudaMalloc(&dy_ref, hq.size() * 2); cudaMalloc(&dy_var, hq.size() * 2);
    const size_t max_tiles = size_t(T) * g;  // tiles of at least one row
    cudaMalloc(&done, 4); cudaMalloc(&dtiles, max_tiles * sizeof(tqllm_cuda::BidirAttnTile));
    const int one = 1;
    cudaMemcpy(done, &one, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbig, hbig.data(), hbig.size() * 2, cudaMemcpyHostToDevice);

    const float scale = 1.f / std::sqrt(float(hd));
    // route: "device" as found, "96 KB" a V100's opt-in shared memory limit, "volta" the Volta kernels
    for (const char * route : {"device", "96 KB", "volta"}) {
        const bool volta = !std::strcmp(route, "volta");
        if (volta) tqllm_dev::attn_volta_override() = 1;
        // the per-segment reference on the device's route (Volta: the Volta kernel); the launchers fix their block shape
        // on first use, so it never runs under the limit
        for (size_t i = 0; i < lens.size(); ++i) {
            const size_t o = size_t(cu[i]);
            tqllm_cuda::attention_mq256_prefill_bidir(dq + o * qd, dk + o * kd, dv + o * kd, dy_ref + o * qd, done, lens[i], nh, nkv, scale, 0);
        }
        if (!std::strcmp(route, "96 KB")) tqllm_dev::smem_optin_override() = 96 * 1024;
        std::vector<tqllm_cuda::BidirAttnTile> tiles;
        const int rows_per_tile = tqllm_cuda::bidir_attn_tile_rows();
        for (size_t i = 0; i < lens.size(); ++i)
            for (int r0 = 0; r0 < lens[i] * g; r0 += rows_per_tile) tiles.push_back({cu[i], lens[i], r0});
        cudaMemcpy(dtiles, tiles.data(), tiles.size() * sizeof(tqllm_cuda::BidirAttnTile), cudaMemcpyHostToDevice);
        cudaMemset(dy_var, 0xff, hq.size() * 2);
        bool launched = true;
        try {
            tqllm_cuda::attention_mq256_prefill_bidir_varlen(dq, dk, dbig + 2 * qd + kd, R, dy_var, dtiles, int(tiles.size()), nh, nkv, scale, 0);
        } catch (const std::exception & e) {
            std::printf("bidir_attn_varlen [%s]: %s\n", route, e.what());
            launched = false;
        }
        const bool synced = cudaDeviceSynchronize() == cudaSuccess;
        tqllm_dev::smem_optin_override() = 0;
        tqllm_dev::attn_volta_override() = -1;
        check(launched && synced, "bidir_attn_varlen launches and syncs");
        if (!synced) break;  // a trapped kernel leaves the context unusable

        std::vector<uint16_t> a(hq.size()), b(hq.size());
        cudaMemcpy(a.data(), dy_ref, a.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), dy_var, b.size() * 2, cudaMemcpyDeviceToHost);
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
        std::printf("bidir_attn_varlen [%s, %d rows per tile] (strided V): %zu diffs / %zu\n", route, rows_per_tile, diff, a.size());
        check(diff == 0, "attention_mq256_prefill_bidir_varlen bit-identical to per-segment");
    }

    for (void * p : {static_cast<void *>(dq), static_cast<void *>(dk), static_cast<void *>(dv),
                     static_cast<void *>(dbig), static_cast<void *>(dy_ref), static_cast<void *>(dy_var),
                     static_cast<void *>(done), static_cast<void *>(dtiles)})
        cudaFree(p);
}

void test_model_packed_vs_single() {
    const char * gguf = std::getenv("TQLLM_PPLX_GGUF");
    if (!gguf) return;
    auto model = tqllm::PplxEmbedder::load(gguf, 0, tqllm::PplxEmbedder::Mode::fast);
    const std::vector<size_t> lens = {19, 37, 65, 140, 512};
    std::vector<tqllm::EmbedInput> ins;
    for (size_t idx = 0; idx < lens.size(); ++idx) {
        tqllm::EmbedInput in;
        for (size_t i = 0; i < lens[idx]; ++i) in.ids.push_back(100 + uint32_t((i * 2654435761u + idx * 97) % 10000));
        in.spans = {{1, uint32_t(lens[idx])}};
        ins.push_back(std::move(in));
    }
    const auto packed = model->embed_many(ins);
    double min_cos = 1.0;
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto single = model->embed(ins[i]);
        min_cos = std::min(min_cos, vec_cosine(packed[i], single));
    }
    std::printf("model packed vs single (%zu inputs): min_cos=%.8f\n", ins.size(), min_cos);
    check(min_cos >= 0.9999, "packed embed_many matches single embed cosine >= 0.9999");
}

}  // namespace

int main() {
    // no skip on Volta: the fast embedding path runs there (Volta attention kernels, sequential GDN)
    test_q8_vec();
    test_add_rms();
    test_conv_and_gdn_varlen(false);
    test_conv_and_gdn_varlen(true);
    test_bidir_attn_varlen();
    test_model_packed_vs_single();
    std::printf("pplx embed packed: %s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
