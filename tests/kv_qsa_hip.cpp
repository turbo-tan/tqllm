// Native AMD ROCm/HIP wave32 test suite for KV formats (bf16, qsa-q8, qsa-q8q4), norm_rope,
// QSA attention (decode direct/split/grouped + WMMA prefill + dense causal + dual-stream isolation),
// QSA selector/indexer (FP32 + WMMA scoring, zero-CUB radix top-k & descending uint64 radix sort,
// raw-key ring/mirror + repeated rollbacks, dpos + no-table fallback, tree dpos),
// QsaGather (list + multi-level recursive scan + 4-way LRU host-KV cache), and HIP graph capture/replay.
#include "graph_capture.hpp"
#include "hip_test_device.hpp"
#include "kv_format.hpp"
#include "kv_qsa.cuh"
#include "kv_records.hpp"
#include "norm_rope.cuh"
#include "qsa_gather_state.hpp"
#include "qsa_rules.hpp"
#include "qsa_select.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void ck(cudaError_t rc, const char * where = "cuda") {
    if (rc != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(rc));
}

void require(bool ok, const std::string & msg) {
    if (!ok) throw std::runtime_error(msg);
}

bool throws_any(const std::function<void()> & fn) {
    try {
        fn();
        return false;
    } catch (const std::exception &) {
        (void) cudaGetLastError();
        return true;
    }
}

struct StreamGuard {
    cudaStream_t s = nullptr;
    StreamGuard() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream create"); }
    ~StreamGuard() {
        if (s) (void) cudaStreamDestroy(s);
    }
    StreamGuard(const StreamGuard &) = delete;
    StreamGuard & operator=(const StreamGuard &) = delete;
};

struct SplitModeGuard {
    SplitModeGuard(int splits, bool grouped = true) {
        tqllm_cuda::qsa_set_split(splits);
        tqllm_cuda::qsa_set_split_grouped(grouped);
    }
    ~SplitModeGuard() {
        tqllm_cuda::qsa_set_split(-1);
        tqllm_cuda::qsa_set_split_grouped(true);
    }
};

struct RopePosGuard {
    explicit RopePosGuard(bool on) { tqllm_cuda::fn_set_rope_positions(on); }
    ~RopePosGuard() { tqllm_cuda::fn_set_rope_positions(true); }
};

template <class T>
struct DevBuf {
    T * p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        ck(cudaMalloc(&p, std::max<size_t>(1u, count) * sizeof(T)), "DevBuf malloc");
    }
    ~DevBuf() {
        if (p) (void) cudaFree(p);
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void zero() {
        if (n) ck(cudaMemset(p, 0, n * sizeof(T)), "DevBuf zero");
    }
    void upload(const std::vector<T> & v) {
        require(v.size() <= n, "DevBuf upload overflow");
        if (!v.empty()) ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "DevBuf upload");
    }
    std::vector<T> download() const {
        std::vector<T> out(n);
        if (n) ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "DevBuf download");
        return out;
    }
};

template <class T>
std::vector<T> download_vec(const T * dev_ptr, size_t count) {
    std::vector<T> out(count);
    if (count) ck(cudaMemcpy(out.data(), dev_ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "download_vec");
    return out;
}

template <class T>
bool eq_bits(const std::vector<T> & a, const std::vector<T> & b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

struct HostMapped {
    void * h = nullptr;
    void * d = nullptr;
    size_t bytes = 0;
    explicit HostMapped(size_t nbytes) : bytes(nbytes) {
        ck(cudaHostAlloc(&h, std::max<size_t>(1u, nbytes), cudaHostAllocMapped), "HostMapped alloc");
        ck(cudaHostGetDevicePointer(&d, h, 0), "HostMapped devptr");
    }
    ~HostMapped() {
        if (h) (void) cudaFreeHost(h);
    }
    HostMapped(const HostMapped &) = delete;
    HostMapped & operator=(const HostMapped &) = delete;
};

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "cosine_sim non-finite input");
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / std::sqrt(std::max(1e-30, na * nb));
}

double max_rel_err(const std::vector<float> & got, const std::vector<float> & ref) {
    require(got.size() == ref.size(), "max_rel_err size mismatch");
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        require(std::isfinite(got[i]) && std::isfinite(ref[i]), "max_rel_err non-finite value");
        num = std::max(num, std::fabs(double(got[i]) - double(ref[i])));
        den = std::max(den, std::fabs(double(ref[i])));
    }
    return num / std::max(den, 1e-30);
}

std::vector<float> rand_f32(std::mt19937 & rng, size_t n, float sd = 0.5f) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (auto & x : v) x = nd(rng);
    return v;
}

std::vector<__nv_bfloat16> rand_bf16(std::mt19937 & rng, size_t n, float sd = 1.0f) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<__nv_bfloat16> v(n);
    for (auto & x : v) x = __float2bfloat16_rn(nd(rng));
    return v;
}

// 1. KV format registry & accurate capability reporting + explicit refusals
void test_kv_registry_and_metadata() {
    const auto names = tqllm::kv_format_names();
    require(std::find(names.begin(), names.end(), "bf16") != names.end(), "missing bf16");
    require(std::find(names.begin(), names.end(), "qsa-q8") != names.end(), "missing qsa-q8");
    require(std::find(names.begin(), names.end(), "qsa-q8q4") != names.end(), "missing qsa-q8q4");
    require(throws_any([] { (void) tqllm::kv_format("nonexistent-kv"); }), "unknown kv format must throw");

    const auto * fbf = tqllm::kv_format("bf16");
    const auto * fq8 = tqllm::kv_format("qsa-q8");
    const auto * fq84 = tqllm::kv_format("qsa-q8q4");
    require(fbf->selected_ok() && !fbf->compressed() && !fbf->qsa_ok() && !fbf->tree_ok(), "bf16 caps");
    require(fbf->key_bytes(1, 2, 256) == 1024u && fbf->value_bytes(1, 2, 256) == 1024u, "bf16 bytes");
    require(fq8->selected_ok() && fq8->key_bytes(1, 2, 256) == 544u && fq8->value_bytes(1, 2, 256) == 544u, "q8 bytes");
    require(fq84->selected_ok() && fq84->key_bytes(1, 2, 256) == 544u && fq84->value_bytes(1, 2, 256) == 288u, "q8q4 bytes");
    tqllm::KvStep dummy{};
    require(throws_any([&] { fbf->write_and_attend(dummy); }), "bf16 write_and_attend must refuse before mutating");
    require(throws_any([&] { fq8->write_and_attend(dummy); }), "qsa-q8 write_and_attend must refuse");
    require(throws_any([&] { fq84->write_and_attend(dummy); }), "qsa-q8q4 write_and_attend must refuse");
    require(tqllm_cuda::qsa_tc_ok(16, 2, 256) && tqllm_cuda::qsa_tc_ok(24, 2, 256), "qsa_tc_ok G=8/12");
    require(!tqllm_cuda::qsa_tc_ok(16, 2, 128) && !tqllm_cuda::qsa_tc_ok(8, 2, 256), "qsa_tc_ok rejects non-QSA shapes");
    // Self-check that NaN is rejected by numerical comparators.
    require(throws_any([] { (void) max_rel_err({std::numeric_limits<float>::quiet_NaN()}, {1.0f}); }),
            "max_rel_err must reject NaN");
}

// 2. norm_rope.cu (non-interleaved, interleaved, and M-RoPE table)
void test_norm_rope() {
    std::mt19937 rng(101);
    const int heads = 4, dim = 128, rot = 64, pos0 = 17;
    const float theta = 1000000.0f, eps = 1e-6f;
    for (bool interleaved : {false, true}) {
        for (int n : {5, 72}) {
            const int in_stride = interleaved ? (2 * dim) : dim;
            const auto hx = rand_f32(rng, size_t(n) * heads * in_stride, 0.7f);
            const auto hw = rand_f32(rng, dim, 0.5f);
            DevBuf<float> dx(hx.size()), dw(dim), dout(size_t(n) * heads * dim);
            dx.upload(hx);
            dw.upload(hw);
            tqllm_cuda::fn_norm_rope(dx.p, dw.p, dout.p, heads, dim, n, pos0, rot, theta, eps, interleaved, nullptr);
            ck(cudaDeviceSynchronize(), "fn_norm_rope");
            const auto got = dout.download();
            const int half = rot / 2;
            std::vector<float> ref(got.size());
            for (int t = 0; t < n; ++t) {
                for (int h = 0; h < heads; ++h) {
                    const float * src = hx.data() + (size_t(t) * heads + h) * in_stride;
                    double ss = 0.0;
                    for (int d = 0; d < dim; ++d) ss += double(src[d]) * double(src[d]);
                    const float inv = 1.0f / std::sqrt(float(ss / dim) + eps);
                    for (int d = 0; d < dim; ++d) {
                        float v = src[d] * inv * hw[d];
                        if (d < rot) {
                            const int pair = d % half;
                            const double angle = double(pos0 + t) / std::pow(double(theta), double(2 * pair) / rot);
                            const float c = float(std::cos(angle)), s = float(std::sin(angle));
                            const int od = d < half ? d + half : d - half;
                            const float ov = src[od] * inv * hw[od];
                            v = d < half ? (v * c - ov * s) : (v * c + ov * s);
                        }
                        ref[(size_t(t) * heads + h) * dim + d] = v;
                    }
                }
            }
            require(max_rel_err(got, ref) < 2e-5,
                    "fn_norm_rope n=" + std::to_string(n) + " inter=" + std::to_string(interleaved));
        }
    }

    // M-RoPE table
    const int m_pos = 16, m_rot = 64;
    std::vector<int> mpos(size_t(m_pos) * 3);
    for (int i = 0; i < m_pos; ++i) {
        mpos[3 * i + 0] = i;
        mpos[3 * i + 1] = i + 3;
        mpos[3 * i + 2] = i + 7;
    }
    DevBuf<int> d_mpos(mpos.size());
    DevBuf<float2> d_mtab(size_t(m_pos) * (m_rot / 2));
    d_mpos.upload(mpos);
    tqllm_cuda::fn_rope_table_mrope(d_mtab.p, m_pos, d_mpos.p, m_pos, 0, m_rot, theta, 8, 8, nullptr);
    ck(cudaDeviceSynchronize(), "fn_rope_table_mrope");
    const auto htab = d_mtab.download();
    for (int c = 0; c < m_pos; ++c) {
        for (int pair = 0; pair < m_rot / 2; ++pair) {
            const int p = (pair % 3 == 1 && pair < 24) ? mpos[3 * c + 1]
                        : (pair % 3 == 2 && pair < 24) ? mpos[3 * c + 2]
                                                       : mpos[3 * c + 0];
            const double ang = double(p) / std::pow(double(theta), double(2 * pair) / m_rot);
            const float2 cs = htab[size_t(c) * (m_rot / 2) + pair];
            require(std::isfinite(cs.x) && std::isfinite(cs.y) &&
                        std::fabs(cs.x - float(std::cos(ang))) < 1e-5f &&
                        std::fabs(cs.y - float(std::sin(ang))) < 1e-5f,
                    "mrope mismatch");
        }
    }
}

// 3. QSA KV quantization (single + multi), attention (BF16/Q8/Q4 decode + slices 21..32 + splits=1 width=8192
//    + WMMA prefill + dense causal + concurrent dual-stream isolation)
void test_qsa_quant_and_attention() {
    const auto * fbf = tqllm::kv_format("bf16");
    const auto * fq8 = tqllm::kv_format("qsa-q8");
    const auto * fq84 = tqllm::kv_format("qsa-q8q4");
    const int kvh = 2, dim = 256;

    // Test both G=8 (heads=16, Qwen4-35B-A3B) and G=12 (heads=24, Flash-Next)
    for (int heads : {16, 24}) {
        const int cells = 2048, width = 1027;
        for (int tokens : {1, 8, 48}) {
            std::mt19937 rng(uint32_t(heads * 100 + tokens));
            const auto hk = rand_bf16(rng, size_t(cells) * kvh * dim, 1.0f);
            const auto hv = rand_bf16(rng, size_t(cells) * kvh * dim, 1.0f);
            const auto hq = rand_f32(rng, size_t(tokens) * heads * dim, 0.25f);
            std::vector<int32_t> hpos(size_t(tokens) * width);
            std::vector<uint8_t> hval(hpos.size());
            std::vector<int32_t> pool(cells);
            std::iota(pool.begin(), pool.end(), 0);
            std::uniform_int_distribution<int> vv(0, 9);
            for (int t = 0; t < tokens; ++t) {
                std::shuffle(pool.begin(), pool.end(), rng);
                for (int r = 0; r < width; ++r) {
                    hpos[size_t(t) * width + r] = (r == width - 1) ? -1 : ((r == width - 2) ? (cells - tokens + t + 3) : pool[r]);
                    hval[size_t(t) * width + r] = (r % 11 != 0) && (vv(rng) != 0);
                }
            }

            DevBuf<__nv_bfloat16> dk(hk.size()), dv(hv.size()), dk_den(hk.size()), dv_den(hv.size());
            DevBuf<tqllm_cuda::Q8KV256> dk_q8(size_t(cells) * kvh), dv_q8(size_t(cells) * kvh);
            DevBuf<tqllm_cuda::Q4KV256> dv_q4(size_t(cells) * kvh);
            DevBuf<float> dq(hq.size()), dref(hq.size()), dout(hq.size()), dper(hq.size()), d1(size_t(heads) * dim);
            DevBuf<int32_t> dp(hpos.size());
            DevBuf<uint8_t> dval(hval.size());
            dk.upload(hk);
            dv.upload(hv);
            dq.upload(hq);
            dp.upload(hpos);
            dval.upload(hval);

            // Two-slice quantize with dense BF16 mirror check
            const int half = cells / 2;
            tqllm_cuda::qsa_quantize_kv(dk.p, dv.p, dk_q8.p, dv_q8.p, kvh, dim, half, 0,
                                        tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, nullptr, nullptr,
                                        dk_den.p, dv_den.p, cells);
            tqllm_cuda::qsa_quantize_kv(dk.p + size_t(half) * kvh * dim, dv.p + size_t(half) * kvh * dim,
                                        dk_q8.p, dv_q8.p, kvh, dim, cells - half, half,
                                        tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, nullptr, nullptr,
                                        dk_den.p, dv_den.p, cells);
            tqllm_cuda::qsa_quantize_kv(dk.p, dv.p, dk_q8.p, dv_q4.p, kvh, dim, cells, 0,
                                        tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_quantize_kv");
            require(eq_bits(dk_den.download(), hk), "dense mirror K mismatch");
            require(eq_bits(dv_den.download(), hv), "dense mirror V mismatch");

            const int first = cells - tokens;
            tqllm_cuda::QsaDeviceSelection sel{dp.p, dval.p, width};
            tqllm_cuda::qsa_set_tc(0);
            DevBuf<float> dsc(size_t(tokens) * heads * width), dinv(size_t(tokens) * heads);
            tqllm_cuda::qsa_attention_grouped(dq.p, dk.p, dv.p, sel, dsc.p, dinv.p, dref.p, tokens, first,
                                              heads, kvh, dim, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_attention_grouped scalar");
            const auto href = dref.download();

            tqllm_cuda::qsa_set_tc(4);
            tqllm_cuda::qsa_set_split_grouped(true);
            fbf->attend_selected({dk.p, dv.p, dq.p, dout.p, dp.p, dval.p, width, tokens, first, heads, kvh, dim,
                                  nullptr, nullptr, nullptr});
            ck(cudaDeviceSynchronize(), "bf16 attend_selected");
            require(max_rel_err(dout.download(), href) < (tokens >= 32 ? 2e-2 : 2e-3),
                    "bf16 err heads=" + std::to_string(heads) + " tok=" + std::to_string(tokens));

            auto check_quant = [&](const char * tag, const tqllm::KvFormat * fmt, void * vk, double min_cos) {
                tqllm_cuda::qsa_set_split_grouped(true);
                fmt->attend_selected({dk_q8.p, vk, dq.p, dout.p, dp.p, dval.p, width, tokens, first, heads, kvh, dim,
                                      nullptr, nullptr, nullptr});
                ck(cudaDeviceSynchronize(), tag);
                const auto hgrp = dout.download();
                const double c_bf = cosine_sim(href, hgrp);
                require(c_bf > min_cos, std::string(tag) + " bf16 cos=" + std::to_string(c_bf));
                if (tokens < 32) {
                    tqllm_cuda::qsa_set_split_grouped(false);
                    fmt->attend_selected({dk_q8.p, vk, dq.p, dper.p, dp.p, dval.p, width, tokens, first, heads, kvh, dim,
                                          nullptr, nullptr, nullptr});
                    tqllm_cuda::qsa_set_split_grouped(true);
                    ck(cudaDeviceSynchronize(), "split per-head");
                    const auto hper = dper.download();
                    require(cosine_sim(hper, hgrp) > 0.99999 && max_rel_err(hgrp, hper) < 2e-3,
                            std::string(tag) + " split_grouped vs per-head mismatch");
                    if (tokens == 8) {
                        for (int t = 0; t < tokens; ++t) {
                            fmt->attend_selected({dk_q8.p, vk, dq.p + size_t(t) * heads * dim, d1.p,
                                                  dp.p + size_t(t) * width, dval.p + size_t(t) * width,
                                                  width, 1, first + t, heads, kvh, dim, nullptr, nullptr, nullptr});
                            ck(cudaDeviceSynchronize(), "alone");
                            std::vector<float> hs(hgrp.begin() + size_t(t) * heads * dim,
                                                  hgrp.begin() + size_t(t + 1) * heads * dim);
                            require(eq_bits(d1.download(), hs), std::string(tag) + " alone vs batch-8 bit mismatch");
                        }
                    }
                }
            };
            check_quant("qsa-q8", fq8, dv_q8.p, 0.9995);
            check_quant("qsa-q8q4", fq84, dv_q4.p, 0.992);

            // Dense causal WMMA vs explicit identity selection -> exact bit-identity
            if (tokens >= 32) {
                const int d_pos0 = 100, d_tok = 48, d_w = d_pos0 + d_tok;
                std::vector<int32_t> ip(size_t(d_tok) * d_w);
                std::vector<uint8_t> iv(ip.size());
                for (int t = 0; t < d_tok; ++t) {
                    for (int i = 0; i < d_w; ++i) {
                        ip[size_t(t) * d_w + i] = i;
                        iv[size_t(t) * d_w + i] = (i <= d_pos0 + t) ? 1 : 0;
                    }
                }
                DevBuf<int32_t> dip(ip.size());
                DevBuf<uint8_t> div(iv.size());
                dip.upload(ip);
                div.upload(iv);
                DevBuf<float> d_den(hq.size()), d_id(hq.size());
                tqllm_cuda::qsa_set_tc(4);
                require(tqllm_cuda::qsa_attention_dense_tc(dq.p, dk.p, dv.p, d_den.p, d_tok, d_pos0 + 1,
                                                           heads, kvh, dim, nullptr),
                        "dense_tc must run");
                tqllm_cuda::qsa_attention_grouped(dq.p, dk.p, dv.p, {dip.p, div.p, d_w}, nullptr, nullptr, d_id.p,
                                                  d_tok, d_pos0 + 1, heads, kvh, dim, nullptr);
                ck(cudaDeviceSynchronize(), "dense_tc vs identity");
                require(eq_bits(d_den.download(), d_id.download()), "dense_tc must match identity selection");
                require(tqllm_cuda::qsa_attention_dense_tc_fmt(dq.p, dk_q8.p, dv_q4.p, d_id.p, d_tok, d_pos0 + 1,
                                                               heads, kvh, dim, tqllm_cuda::QsaKvKind::Q8,
                                                               tqllm_cuda::QsaKvKind::Q4, nullptr),
                        "dense_tc_fmt q8q4");
                ck(cudaDeviceSynchronize(), "dense_tc_fmt");
                require(cosine_sim(d_den.download(), d_id.download()) > 0.992, "dense_tc_fmt q8q4 cosine");
            }
        }
    }

    // Regression: quantized G=12 batches of 21, 22, 31, 32 tokens (covers split token-slicing across 21/22 boundary)
    {
        std::mt19937 rng(314);
        const int heads = 24, cells = 256, width = 128;
        const auto hk = rand_bf16(rng, size_t(cells) * kvh * dim, 1.0f);
        const auto hv = rand_bf16(rng, size_t(cells) * kvh * dim, 1.0f);
        DevBuf<__nv_bfloat16> dk(hk.size()), dv(hv.size());
        DevBuf<tqllm_cuda::Q8KV256> dk_q8(size_t(cells) * kvh), dv_q8(size_t(cells) * kvh);
        DevBuf<tqllm_cuda::Q4KV256> dv_q4(size_t(cells) * kvh);
        dk.upload(hk);
        dv.upload(hv);
        tqllm_cuda::qsa_quantize_kv(dk.p, dv.p, dk_q8.p, dv_q8.p, kvh, dim, cells, 0,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, nullptr);
        tqllm_cuda::qsa_quantize_kv(dk.p, dv.p, dk_q8.p, dv_q4.p, kvh, dim, cells, 0,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);
        for (int tokens : {21, 22, 31, 32}) {
            const auto hq = rand_f32(rng, size_t(tokens) * heads * dim, 0.25f);
            std::vector<int32_t> hpos(size_t(tokens) * width);
            std::vector<uint8_t> hval(hpos.size(), 1);
            for (int t = 0; t < tokens; ++t) {
                for (int r = 0; r < width; ++r) hpos[size_t(t) * width + r] = (r * 3 + t) % (cells - tokens + t);
            }
            DevBuf<float> dq(hq.size()), dref(hq.size()), dout(hq.size()), dsc(size_t(tokens) * heads * width),
                dinv(size_t(tokens) * heads);
            DevBuf<int32_t> dp(hpos.size());
            DevBuf<uint8_t> dval(hval.size());
            dq.upload(hq); dp.upload(hpos); dval.upload(hval);
            const int first = cells - tokens;
            tqllm_cuda::qsa_set_tc(0);
            tqllm_cuda::qsa_attention_grouped(dq.p, dk.p, dv.p, {dp.p, dval.p, width}, dsc.p, dinv.p, dref.p,
                                              tokens, first, heads, kvh, dim, nullptr);
            tqllm_cuda::qsa_set_tc(4);
            ck(cudaDeviceSynchronize(), "g12 ref");
            const auto href = dref.download();
            fq8->attend_selected({dk_q8.p, dv_q8.p, dq.p, dout.p, dp.p, dval.p, width, tokens, first, heads, kvh, dim,
                                  nullptr, nullptr, nullptr});
            ck(cudaDeviceSynchronize(), "g12 q8");
            require(cosine_sim(href, dout.download()) > 0.999, "g12 q8 tok=" + std::to_string(tokens));
            fq84->attend_selected({dk_q8.p, dv_q4.p, dq.p, dout.p, dp.p, dval.p, width, tokens, first, heads, kvh, dim,
                                   nullptr, nullptr, nullptr});
            ck(cudaDeviceSynchronize(), "g12 q8q4");
            require(cosine_sim(href, dout.download()) > 0.99, "g12 q8q4 tok=" + std::to_string(tokens));
        }
    }

    // Regression: splits=1 at max width=8192 (exercises BF16 attention_direct_k AND quantized attention_split_k without LDS overflow)
    {
        std::mt19937 rng(415);
        const int heads = 16, cells = 8192, width = 8192;
        const auto hk = rand_bf16(rng, size_t(cells) * kvh * dim, 0.8f);
        const auto hv = rand_bf16(rng, size_t(cells) * kvh * dim, 0.8f);
        const auto hq = rand_f32(rng, size_t(heads) * dim, 0.25f);
        std::vector<int32_t> hpos(width);
        std::iota(hpos.begin(), hpos.end(), 0);
        std::vector<uint8_t> hval(width, 1);
        DevBuf<__nv_bfloat16> dk(hk.size()), dv(hv.size());
        DevBuf<tqllm_cuda::Q8KV256> dk_q8(size_t(cells) * kvh), dv_q8(size_t(cells) * kvh);
        DevBuf<float> dq(hq.size()), o_dir(hq.size()), o_sp(hq.size()), o_q8(hq.size());
        DevBuf<int32_t> dp(width);
        DevBuf<uint8_t> dval(width);
        dk.upload(hk); dv.upload(hv); dq.upload(hq); dp.upload(hpos); dval.upload(hval);
        tqllm_cuda::qsa_quantize_kv(dk.p, dv.p, dk_q8.p, dv_q8.p, kvh, dim, cells, 0,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, nullptr);
        tqllm_cuda::qsa_attention_direct(dq.p, dk.p, dv.p, {dp.p, dval.p, width}, o_sp.p, 1, cells, heads, kvh, dim, nullptr);
        {
            SplitModeGuard sm(1, true);
            tqllm_cuda::qsa_attention_direct(dq.p, dk.p, dv.p, {dp.p, dval.p, width}, o_dir.p, 1, cells, heads, kvh, dim, nullptr);
            fq8->attend_selected({dk_q8.p, dv_q8.p, dq.p, o_q8.p, dp.p, dval.p, width, 1, cells, heads, kvh, dim,
                                  nullptr, nullptr, nullptr});
        }
        ck(cudaDeviceSynchronize(), "width=8192 splits=1");
        const auto hsp = o_sp.download(), hdir = o_dir.download(), hq8 = o_q8.download();
        require(max_rel_err(hdir, hsp) < 2e-3, "attention_direct_k vs split width=8192 mismatch");
        require(cosine_sim(hdir, hq8) > 0.999, "qsa-q8 splits=1 width=8192 mismatch");
    }

    // Regression: concurrent split attention on two nonblocking streams must not clobber scratch
    {
        std::mt19937 rng(516);
        const int heads = 16, cells = 1024, width = 1024, tokens = 4;
        const auto hk = rand_bf16(rng, size_t(cells) * kvh * dim, 1.0f);
        const auto hv = rand_bf16(rng, size_t(cells) * kvh * dim, 1.0f);
        const auto hqA = rand_f32(rng, size_t(tokens) * heads * dim, 0.3f);
        const auto hqB = rand_f32(rng, size_t(tokens) * heads * dim, 0.3f);
        std::vector<int32_t> hpA(size_t(tokens) * width), hpB(size_t(tokens) * width);
        std::vector<uint8_t> hvA(hpA.size(), 1), hvB(hpB.size(), 1);
        for (size_t i = 0; i < hpA.size(); ++i) {
            hpA[i] = int32_t((i * 7 + 1) % (cells - tokens));
            hpB[i] = int32_t((i * 13 + 5) % (cells - tokens));
        }
        DevBuf<__nv_bfloat16> dk(hk.size()), dv(hv.size());
        DevBuf<float> dqA(hqA.size()), dqB(hqB.size()), refA(hqA.size()), refB(hqB.size()),
            gotA(hqA.size()), gotB(hqB.size());
        DevBuf<int32_t> dpA(hpA.size()), dpB(hpB.size());
        DevBuf<uint8_t> dvA(hvA.size()), dvB(hvB.size());
        dk.upload(hk); dv.upload(hv); dqA.upload(hqA); dqB.upload(hqB);
        dpA.upload(hpA); dpB.upload(hpB); dvA.upload(hvA); dvB.upload(hvB);
        StreamGuard sA, sB;
        tqllm_cuda::qsa_attention_direct(dqA.p, dk.p, dv.p, {dpA.p, dvA.p, width}, refA.p, tokens, cells - tokens, heads, kvh, dim, sA.s);
        ck(cudaStreamSynchronize(sA.s), "dual refA");
        tqllm_cuda::qsa_attention_direct(dqB.p, dk.p, dv.p, {dpB.p, dvB.p, width}, refB.p, tokens, cells - tokens, heads, kvh, dim, sB.s);
        ck(cudaStreamSynchronize(sB.s), "dual refB");
        const auto hrA = refA.download(), hrB = refB.download();
        for (int iter = 0; iter < 8; ++iter) {
            tqllm_cuda::qsa_attention_direct(dqA.p, dk.p, dv.p, {dpA.p, dvA.p, width}, gotA.p, tokens, cells - tokens, heads, kvh, dim, sA.s);
            tqllm_cuda::qsa_attention_direct(dqB.p, dk.p, dv.p, {dpB.p, dvB.p, width}, gotB.p, tokens, cells - tokens, heads, kvh, dim, sB.s);
        }
        ck(cudaStreamSynchronize(sA.s), "dual syncA");
        ck(cudaStreamSynchronize(sB.s), "dual syncB");
        require(eq_bits(gotA.download(), hrA) && eq_bits(gotB.download(), hrB),
                "concurrent dual-stream attention scratch clobber detected");

        // Regression: two host threads using the per-thread default stream (nullptr) must get distinct scratch.
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::string errA, errB;
        auto worker = [&](DevBuf<float> & q, DevBuf<int32_t> & p, DevBuf<uint8_t> & v, DevBuf<float> & out,
                          std::string & err) {
            try {
                ready.fetch_add(1);
                while (!go.load()) std::this_thread::yield();
                for (int iter = 0; iter < 8; ++iter) {
                    tqllm_cuda::qsa_attention_direct(q.p, dk.p, dv.p, {p.p, v.p, width}, out.p,
                                                     tokens, cells - tokens, heads, kvh, dim, nullptr);
                }
                ck(cudaDeviceSynchronize(), "per-thread default stream sync");
            } catch (const std::exception & e) {
                err = e.what();
            }
        };
        std::thread tA(worker, std::ref(dqA), std::ref(dpA), std::ref(dvA), std::ref(gotA), std::ref(errA));
        std::thread tB(worker, std::ref(dqB), std::ref(dpB), std::ref(dvB), std::ref(gotB), std::ref(errB));
        while (ready.load() < 2) std::this_thread::yield();
        go.store(true);
        tA.join();
        tB.join();
        require(errA.empty() && errB.empty(), "per-thread default stream attention failed: " + (errA.empty() ? errB : errA));
        require(eq_bits(gotA.download(), hrA) && eq_bits(gotB.download(), hrB),
                "concurrent per-thread default stream attention scratch clobber detected");

        // Stream scratch pool stays bounded: cycling through more streams than the per-device cap stays correct.
        std::vector<cudaStream_t> streams(10, nullptr);
        DevBuf<float> pool_out(hqA.size() * streams.size());
        for (size_t i = 0; i < streams.size(); ++i) {
            ck(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking), "pool test stream create");
            tqllm_cuda::qsa_attention_direct(dqA.p, dk.p, dv.p, {dpA.p, dvA.p, width},
                                             pool_out.p + i * hqA.size(), tokens, cells - tokens, heads, kvh, dim,
                                             streams[i]);
        }
        for (cudaStream_t s : streams) {
            ck(cudaStreamSynchronize(s), "pool test sync");
            ck(cudaStreamDestroy(s), "pool test stream destroy");
        }
        const auto pool_h = pool_out.download();
        for (size_t i = 0; i < streams.size(); ++i) {
            const std::vector<float> slice(pool_h.begin() + i * hqA.size(),
                                           pool_h.begin() + (i + 1) * hqA.size());
            require(eq_bits(slice, hrA), "stream scratch pool reuse/eviction corrupted attention output");
        }
    }

    // All-invalid selection -> exact 0.0f output (no NaN)
    {
        const int heads = 16, width = 64;
        std::mt19937 rng(777);
        DevBuf<__nv_bfloat16> dk(size_t(64) * kvh * dim), dv(size_t(64) * kvh * dim);
        DevBuf<float> dq(size_t(heads) * dim), dout(size_t(heads) * dim);
        DevBuf<int32_t> dp(width);
        DevBuf<uint8_t> dval(width);
        dk.upload(rand_bf16(rng, size_t(64) * kvh * dim));
        dv.upload(rand_bf16(rng, size_t(64) * kvh * dim));
        dq.upload(rand_f32(rng, size_t(heads) * dim));
        dp.upload(std::vector<int32_t>(width, -1));
        dval.upload(std::vector<uint8_t>(width, 0));
        tqllm_cuda::qsa_attention_direct(dq.p, dk.p, dv.p, {dp.p, dval.p, width}, dout.p, 1, 64, heads, kvh, dim, nullptr);
        ck(cudaDeviceSynchronize(), "all-invalid direct");
        for (float v : dout.download()) require(v == 0.0f, "all-invalid must output exact 0");
    }

    // qsa_quantize_kv_multi vs single qsa_quantize_kv bit-exact
    {
        std::mt19937 rng(303);
        const int n0 = 5, n1 = 7, total = n0 + n1;
        const auto hk = rand_bf16(rng, size_t(total) * kvh * dim);
        const auto hv = rand_bf16(rng, size_t(total) * kvh * dim);
        DevBuf<__nv_bfloat16> dk(hk.size()), dv(hv.size());
        dk.upload(hk);
        dv.upload(hv);
        DevBuf<tqllm_cuda::Q8KV256> rk0(size_t(16) * kvh), rk1(size_t(16) * kvh), mk0(size_t(16) * kvh), mk1(size_t(16) * kvh);
        DevBuf<tqllm_cuda::Q4KV256> rv0(size_t(16) * kvh), rv1(size_t(16) * kvh), mv0(size_t(16) * kvh), mv1(size_t(16) * kvh);
        rk0.zero(); rk1.zero(); mk0.zero(); mk1.zero();
        rv0.zero(); rv1.zero(); mv0.zero(); mv1.zero();
        tqllm_cuda::qsa_quantize_kv(dk.p, dv.p, rk0.p, rv0.p, kvh, dim, n0, 3, tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);
        tqllm_cuda::qsa_quantize_kv(dk.p + size_t(n0) * kvh * dim, dv.p + size_t(n0) * kvh * dim,
                                    rk1.p, rv1.p, kvh, dim, n1, 5, tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);
        tqllm_cuda::QsaQuantKvMulti seqs{};
        seqs.count = 2;
        seqs.off[0] = 0; seqs.n[0] = n0; seqs.pos[0] = 3; seqs.k_dst[0] = mk0.p; seqs.v_dst[0] = mv0.p;
        seqs.off[1] = n0; seqs.n[1] = n1; seqs.pos[1] = 5; seqs.k_dst[1] = mk1.p; seqs.v_dst[1] = mv1.p;
        tqllm_cuda::qsa_quantize_kv_multi(dk.p, dv.p, seqs, kvh, dim, tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr);
        ck(cudaDeviceSynchronize(), "qsa_quantize_kv_multi");
        require(eq_bits(rk0.download(), mk0.download()) && eq_bits(rk1.download(), mk1.download()), "multi K mismatch");
        require(eq_bits(rv0.download(), mv0.download()) && eq_bits(rv1.download(), mv1.download()), "multi V mismatch");
    }

    // qsa_gather_flat_bf16 + qsa_attention_selected vs qsa_attention_direct
    {
        std::mt19937 rng(404);
        const int heads = 8, width = 96, cells = 200;
        const auto hk = rand_bf16(rng, size_t(cells) * kvh * dim);
        const auto hv = rand_bf16(rng, size_t(cells) * kvh * dim);
        const auto hq = rand_f32(rng, size_t(heads) * dim, 0.2f);
        std::vector<int32_t> hpos(width);
        std::vector<uint8_t> hval(width);
        for (int i = 0; i < width; ++i) {
            hpos[i] = (i * 5) % cells;
            hval[i] = (i % 7 != 0) ? 1 : 0;
        }
        DevBuf<__nv_bfloat16> dk(hk.size()), dv(hv.size()), gk(size_t(width) * kvh * dim), gv(size_t(width) * kvh * dim);
        DevBuf<float> dq(hq.size()), o1(hq.size()), o2(hq.size());
        DevBuf<int32_t> dp(width);
        DevBuf<uint8_t> dval(width);
        dk.upload(hk); dv.upload(hv); dq.upload(hq); dp.upload(hpos); dval.upload(hval);
        tqllm_cuda::qsa_gather_flat_bf16(dk.p, dv.p, {dp.p, dval.p, width}, gk.p, gv.p, cells, kvh, dim, nullptr);
        tqllm_cuda::qsa_attention_selected(dq.p, gk.p, gv.p, dval.p, o1.p, width, heads, kvh, dim, nullptr);
        tqllm_cuda::qsa_attention_direct(dq.p, dk.p, dv.p, {dp.p, dval.p, width}, o2.p, 1, cells, heads, kvh, dim, nullptr);
        ck(cudaDeviceSynchronize(), "flat gather + selected attn");
        require(max_rel_err(o1.download(), o2.download()) < 1e-5, "attention_selected vs direct mismatch");
    }
}

// 4. QSA scoring (FP32 + WMMA), zero-CUB radix top-k (single + split/merge, CAP<=2048, unaligned, ties), radix sort
void test_qsa_scoring_topk_and_sort() {
    std::mt19937 rng(505);
    const int ratio = 4, heads = 4, dim = 128;

    // 4a. qsa_score_pack fixed vs generic bit-identical + qsa_score_bits FP32 vs WMMA
    {
        const int blocks = 100, tokens = 70, first_pos = 315;
        const auto hk = rand_f32(rng, size_t(blocks) * dim, 0.5f);
        const auto hq = rand_f32(rng, size_t(tokens) * heads * dim, 0.5f);
        DevBuf<float> dk(hk.size()), dq(hq.size());
        dk.upload(hk); dq.upload(hq);

        DevBuf<uint64_t> pack_fix(size_t(tokens) * blocks), pack_gen(size_t(tokens) * blocks);
        tqllm_cuda::qsa_score_pack(dk.p, dq.p, pack_fix.p, blocks, first_pos, ratio, heads, dim, tokens, nullptr, 1);
        tqllm_cuda::qsa_score_pack(dk.p, dq.p, pack_gen.p, blocks, first_pos, ratio, heads, dim, tokens, nullptr, 0);
        ck(cudaDeviceSynchronize(), "qsa_score_pack");
        require(pack_fix.download() == pack_gen.download(), "qsa_score_pack fixed vs generic mismatch");

        DevBuf<uint32_t> bits_fp32(size_t(tokens) * blocks), bits_wmma(size_t(tokens) * blocks);
        ck(cudaMemset(bits_fp32.p, 0xA5, bits_fp32.n * 4u));
        ck(cudaMemset(bits_wmma.p, 0xA5, bits_wmma.n * 4u));
        tqllm_cuda::qsa_score_bits(dk.p, dq.p, bits_fp32.p, blocks, tokens, first_pos, ratio, nullptr, 0);
        tqllm_cuda::qsa_score_bits(dk.p, dq.p, bits_wmma.p, blocks, tokens, first_pos, ratio, nullptr, 1);
        ck(cudaDeviceSynchronize(), "qsa_score_bits");
        const auto bf32 = bits_fp32.download(), bwmma = bits_wmma.download();
        double max_rel = 0.0, den = 0.0;
        for (int t = 0; t < tokens; ++t) {
            const int comp = std::min(blocks, (first_pos + t + 1) / ratio);
            for (int b = 0; b < blocks; ++b) {
                const size_t idx = size_t(t) * blocks + b;
                if (b >= comp) {
                    require(bf32[idx] == 0xA5A5A5A5u && bwmma[idx] == 0xA5A5A5A5u, "score_bits wrote past complete");
                    continue;
                }
                float vf = 0.f, vw = 0.f;
                std::memcpy(&vf, &bf32[idx], 4);
                std::memcpy(&vw, &bwmma[idx], 4);
                require(std::isfinite(vf) && std::isfinite(vw), "score_bits non-finite value");
                den = std::max(den, double(std::fabs(vf)));
                max_rel = std::max(max_rel, double(std::fabs(vf - vw)));
            }
        }
        max_rel /= std::max(den, 1e-30);
        require(max_rel < 5e-4, "score_bits_wmma vs fp32 max_rel=" + std::to_string(max_rel));
    }

    // 4b. qsa_topk_bits: single-CTA vs split/merge bit-exact vs CPU across CAP=513/1024/2048, unaligned rows & ties
    for (int mode = 0; mode < 2; ++mode) {
        const bool heavy_ties = (mode == 1);
        const int blocks = 2603, tokens = 4, first_pos = blocks * ratio - tokens;  // 2603 % 4 != 0 exercises tail path
        std::vector<uint32_t> hscores(size_t(tokens) * blocks);
        std::uniform_real_distribution<float> ud(0.0f, 50.0f);
        for (size_t i = 0; i < hscores.size(); ++i) {
            float v = heavy_ties ? ((i % 3 == 0) ? 12.0f : (i % 3 == 1 ? 12.0001f : ud(rng))) : ud(rng);
            if (v == 0.0f) v = 0.0f;
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            hscores[i] = u;
        }
        DevBuf<uint32_t> dscores(hscores.size());
        dscores.upload(hscores);
        for (int need_cap : {64, 512, 513, 1024, 2048}) {
            const int stride = tqllm_cuda::qsa_topk_stride(need_cap);
            DevBuf<uint64_t> out0(size_t(tokens) * stride), out1(size_t(tokens) * stride);
            DevBuf<uint64_t> part(size_t(tokens) * tqllm_cuda::kQsaTopkSplits * size_t(stride));
            tqllm_cuda::qsa_topk_bits(dscores.p, out0.p, blocks, tokens, first_pos, ratio, need_cap, nullptr, nullptr, 0);
            tqllm_cuda::qsa_topk_bits(dscores.p, out1.p, blocks, tokens, first_pos, ratio, need_cap, nullptr, part.p, 1);
            ck(cudaDeviceSynchronize(), "qsa_topk_bits");
            const auto r0 = out0.download(), r1 = out1.download();
            for (int t = 0; t < tokens; ++t) {
                const int comp = std::min(blocks, (first_pos + t + 1) / ratio);
                const int need = std::min(comp, need_cap);
                std::vector<uint64_t> ref(static_cast<size_t>(comp));
                for (int b = 0; b < comp; ++b) {
                    ref[b] = (uint64_t(hscores[size_t(t) * blocks + b]) << 32) | uint32_t(~uint32_t(b));
                }
                std::sort(ref.begin(), ref.end(), std::greater<uint64_t>());
                for (int i = 0; i < need; ++i) {
                    const uint64_t k0 = r0[size_t(t) * stride + i];
                    const uint64_t k1 = r1[size_t(t) * stride + i];
                    require(k0 == ref[i] && k1 == ref[i],
                            "qsa_topk_bits mismatch need_cap=" + std::to_string(need_cap) + " ties=" + std::to_string(mode));
                }
            }
        }
        // Reject unsupported capacities / invalid ratios / null pointers
        DevBuf<uint64_t> out_rej(2048);
        require(throws_any([&] { tqllm_cuda::qsa_topk_bits(dscores.p, out_rej.p, blocks, 1, first_pos, ratio, 2049, nullptr); }),
                "qsa_topk_bits must reject need_cap > 2048");
        require(throws_any([&] { tqllm_cuda::qsa_topk_bits(dscores.p, out_rej.p, blocks, 1, first_pos, 0, 64, nullptr); }),
                "qsa_topk_bits must reject ratio == 0");
        require(throws_any([&] { tqllm_cuda::qsa_topk_bits(nullptr, out_rej.p, blocks, 1, first_pos, ratio, 64, nullptr); }),
                "qsa_topk_bits must reject null scores");
        require(throws_any([] { tqllm_cuda::QsaBatchScratch bad(4, 128, 0, 32); }),
                "QsaBatchScratch must reject ratio == 0 before division");
        require(throws_any([] { tqllm_cuda::QsaIndexer bad(128, 4, std::numeric_limits<int>::max(), 4, 128, 64, 1e6f, 1e-6f); }),
                "QsaIndexer must reject top_k + ratio overflow");
    }

    // 4c. QsaSelector zero-CUB multi-tile uint64 descending radix sort vs CPU qsa_select_visible
    for (int complete : {37, 2600}) {
        const int cells = complete * ratio + 3;
        const int top_k = 128;
        std::vector<float> bscores(static_cast<size_t>(complete));
        std::uniform_int_distribution<int> idist(0, 25);
        for (int b = 0; b < complete; ++b) bscores[b] = float(idist(rng)) * 0.25f;
        DevBuf<float> dbs(bscores.size());
        dbs.upload(bscores);
        const int width = std::min(cells, top_k + ratio - 1);
        DevBuf<int32_t> dpos(width);
        DevBuf<uint8_t> dval(width);
        tqllm_cuda::QsaSelector sel(cells, ratio, top_k);
        const int got_w = sel.select(dbs.p, cells, cells - 1, dpos.p, dval.p, nullptr);
        ck(cudaDeviceSynchronize(), "QsaSelector::select");
        require(got_w == width, "selector width");
        const auto ref = tqllm::qsa_select_visible(bscores, cells, cells - 1, ratio, top_k);
        require(dpos.download() == ref.positions && dval.download() == ref.valid,
                "QsaSelector vs CPU mismatch complete=" + std::to_string(complete));
    }
}

// 5. QsaRawKeyCache (ring wrap, repeated rollbacks, export/import, transactional multi, dpos + no-table fallback)
//    + QsaIndexer (select, select_batch, full, non-4x128, tree dpos multi-block)
void test_raw_key_cache_and_indexer() {
    std::mt19937 rng(606);
    const int ratio = 4, heads = 4, dim = 128, rot = 64;
    const float theta = 1000000.0f, eps = 1e-6f;
    const auto hknorm = rand_f32(rng, dim, 0.5f);
    const auto hqnorm = rand_f32(rng, dim, 0.5f);
    DevBuf<float> dknorm(dim), dqnorm(dim);
    dknorm.upload(hknorm);
    dqnorm.upload(hqnorm);

    // 5a. Genuine ring wrap + repeated small rollbacks (160 -> 100 -> 67 -> +1) + large rollback + export/import
    {
        const int max_cells = 260, ring = 32;
        const auto all_k = rand_f32(rng, size_t(max_cells) * dim, 0.6f);
        DevBuf<float> dk(all_k.size());
        dk.upload(all_k);

        tqllm_cuda::QsaRawKeyCache c1(max_cells, ratio, dim, ring);
        for (int b = 0; b < 10; ++b) {
            c1.append(dk.p + size_t(b) * 16u * dim, 16, nullptr);
            c1.normalize_new(dknorm.p, rot, theta, eps, nullptr);
        }
        ck(cudaDeviceSynchronize(), "c1 10x16 append");
        require(c1.ring() < 160 && c1.host_raw() != nullptr, "ring must genuinely wrap before rollback test");
        // Two successive rollbacks each <= kRollback (64): 160 -> 100 (-60), then 100 -> 67 (-33).
        // Cells 64..66 were overwritten by cells 152..154 and must be restored from host_raw_.
        c1.truncate(100);
        c1.truncate(67);
        c1.append(dk.p + size_t(67) * dim, 1, nullptr);  // completes block 16 [64..67]
        c1.normalize_new(dknorm.p, rot, theta, eps, nullptr);
        ck(cudaDeviceSynchronize(), "c1 repeated rollback");

        tqllm_cuda::QsaRawKeyCache c_ref(max_cells, ratio, dim, max_cells);
        c_ref.append(dk.p, 68, nullptr);
        c_ref.normalize_new(dknorm.p, rot, theta, eps, nullptr);
        ck(cudaDeviceSynchronize(), "c_ref 68");
        require(eq_bits(download_vec(c1.normalized(), size_t(17) * dim),
                        download_vec(c_ref.normalized(), size_t(17) * dim)),
                "repeated small rollbacks diverged from full-ring reference");

        // Also test single large rollback to cell 23 and export/import/import_from
        c1.truncate(23);
        c1.append(dk.p + size_t(23) * dim, 17, nullptr);
        c1.normalize_new(dknorm.p, rot, theta, eps, nullptr);
        ck(cudaDeviceSynchronize(), "c1 large rollback");
        require(eq_bits(download_vec(c1.normalized(), size_t(10) * dim),
                        download_vec(c_ref.normalized(), size_t(10) * dim)),
                "large rollback from host mirror diverged");

        std::vector<float> exp_raw(size_t(40) * dim), exp_pool(size_t(10) * dim), exp_norm(size_t(10) * dim);
        c1.export_cells(40, exp_raw.data(), exp_pool.data(), exp_norm.data(), nullptr);
        ck(cudaDeviceSynchronize(), "export_cells");
        tqllm_cuda::QsaRawKeyCache c2(max_cells, ratio, dim, ring);
        c2.import_cells(40, 10, exp_raw.data(), exp_pool.data(), exp_norm.data(), nullptr);
        c2.append(dk.p + size_t(40) * dim, 12, nullptr);
        c2.normalize_new(dknorm.p, rot, theta, eps, nullptr);
        tqllm_cuda::QsaRawKeyCache c3(max_cells + 64, ratio, dim, ring);
        c3.import_from(c2, 52, nullptr);
        ck(cudaDeviceSynchronize(), "import_from");
        require(eq_bits(download_vec(c3.normalized(), size_t(13) * dim),
                        download_vec(c_ref.normalized(), size_t(13) * dim)),
                "export/import/import_from mismatch");
    }

    // 5b. Single append_dpos (with wrap + host_raw) + append_multi + append_multi_dpos,
    //     both with RoPE table AND no-table fallback (fn_set_rope_positions(false)), plus transactional rejection
    {
        const int max_cells = 128;
        const auto hk = rand_f32(rng, size_t(48) * dim, 0.5f);
        DevBuf<float> dk(hk.size());
        dk.upload(hk);

        for (bool use_tab : {true, false}) {
            RopePosGuard rg(use_tab);
            tqllm_cuda::QsaIndexer a0(max_cells, ratio, 32, heads, dim, rot, theta, eps);
            tqllm_cuda::QsaIndexer a1(max_cells, ratio, 32, heads, dim, rot, theta, eps);
            tqllm_cuda::QsaIndexer b0(max_cells, ratio, 32, heads, dim, rot, theta, eps);
            tqllm_cuda::QsaIndexer b1(max_cells, ratio, 32, heads, dim, rot, theta, eps);
            tqllm_cuda::QsaIndexer c0(max_cells, ratio, 32, heads, dim, rot, theta, eps);
            tqllm_cuda::QsaIndexer c1(max_cells, ratio, 32, heads, dim, rot, theta, eps);
            tqllm_cuda::QsaRawKeyCache d_single(max_cells, ratio, dim, 32);

            a0.append(dk.p, 7, dknorm.p, nullptr);
            a0.append(dk.p + size_t(7) * dim, 37, dknorm.p, nullptr);  // 44 > ring 32 exercises ring grow in single dpos
            a1.append(dk.p + size_t(7) * dim, 11, dknorm.p, nullptr);

            tqllm_cuda::QsaIndexer::append_multi({&b0, &b1}, dk.p, {0, 7}, {7, 11}, dknorm.p, nullptr);
            DevBuf<int> dpos2(2), dpos1(1);
            dpos2.upload({0, 0});
            tqllm_cuda::QsaIndexer::append_multi_dpos({&c0, &c1}, dk.p, {0, 7}, {7, 11}, dknorm.p, dpos2.p, {0, 0}, nullptr);

            // Single-cache append_norm_dpos with nonzero d_pos and wrap-exceeding count (37 > initial ring 32)
            dpos1.upload({0});
            d_single.append_norm_dpos(dk.p, 7, dknorm.p, rot, theta, eps, dpos1.p, 0, nullptr);
            dpos1.upload({7});
            d_single.append_norm_dpos(dk.p + size_t(7) * dim, 37, dknorm.p, rot, theta, eps, dpos1.p, 7, nullptr);
            ck(cudaDeviceSynchronize(), "append_dpos");

            require(eq_bits(download_vec(a0.keys().normalized(), size_t(1) * dim),
                            download_vec(b0.keys().normalized(), size_t(1) * dim)), "append_multi b0");
            require(eq_bits(download_vec(a1.keys().normalized(), size_t(2) * dim),
                            download_vec(b1.keys().normalized(), size_t(2) * dim)), "append_multi b1");
            require(eq_bits(download_vec(a0.keys().normalized(), size_t(1) * dim),
                            download_vec(c0.keys().normalized(), size_t(1) * dim)), "append_multi_dpos c0");
            require(eq_bits(download_vec(a1.keys().normalized(), size_t(2) * dim),
                            download_vec(c1.keys().normalized(), size_t(2) * dim)), "append_multi_dpos c1");
            require(eq_bits(download_vec(a0.keys().normalized(), size_t(11) * dim),
                            download_vec(d_single.normalized(), size_t(11) * dim)), "single append_norm_dpos");
        }

        // Transactional multi-cache rejection: failing 2nd cache must NOT advance 1st cache
        tqllm_cuda::QsaRawKeyCache ok_c(32, ratio, dim, 32);
        tqllm_cuda::QsaRawKeyCache full_c(8, ratio, dim, 8);
        full_c.append(dk.p, 8, nullptr);
        require(throws_any([&] {
                    tqllm_cuda::QsaRawKeyCache::append_multi({&ok_c, &full_c}, dk.p, {0, 8}, {4, 4}, dknorm.p,
                                                             rot, theta, eps, nullptr);
                }),
                "append_multi must reject overflow on second cache");
        require(ok_c.size() == 0, "failed append_multi must not advance earlier cache");
    }

    // 5c. QsaIndexer: select vs select_batch (4x128 topk, full(), non-4x128) + undersized scratch rejection
    {
        auto verify_batch_vs_single = [&](tqllm_cuda::QsaIndexer & ix, const DevBuf<float> & dq,
                                          const DevBuf<float> & dqnorm_buf, int first_pos, int nq, int h, int d,
                                          tqllm_cuda::QsaBatchScratch & sc, const char * tag) {
            const auto batch = ix.select_batch(dq.p, dqnorm_buf.p, first_pos, nq, sc, nullptr);
            ck(cudaDeviceSynchronize(), tag);
            const auto bp = download_vec(batch.positions, size_t(nq) * batch.width);
            const auto bv = download_vec(batch.valid, size_t(nq) * batch.width);
            for (int t = 0; t < nq; ++t) {
                const auto one = ix.select(dq.p + size_t(t) * h * d, dqnorm_buf.p, first_pos + t, nullptr);
                ck(cudaDeviceSynchronize(), "select one");
                require(one.width == batch.width, std::string(tag) + " width mismatch");
                const auto op = download_vec(one.positions, size_t(one.width));
                const auto ov = download_vec(one.valid, size_t(one.width));
                require(std::memcmp(op.data(), bp.data() + size_t(t) * batch.width, op.size() * 4u) == 0 &&
                            std::memcmp(ov.data(), bv.data() + size_t(t) * batch.width, ov.size()) == 0,
                        std::string(tag) + " mismatch at t=" + std::to_string(t));
            }
        };

        const int max_cells = 300, ncells = 223, top_k = 64, nq = 6, first_pos = ncells - nq;
        DevBuf<float> dk(size_t(ncells) * dim), dq(size_t(nq) * heads * dim);
        dk.upload(rand_f32(rng, size_t(ncells) * dim, 0.5f));
        dq.upload(rand_f32(rng, size_t(nq) * heads * dim, 0.5f));
        tqllm_cuda::QsaIndexer ix(max_cells, ratio, top_k, heads, dim, rot, theta, eps);
        ix.append(dk.p, ncells, dknorm.p, nullptr);
        tqllm_cuda::QsaBatchScratch sc(nq, max_cells, ratio, top_k);
        verify_batch_vs_single(ix, dq, dqnorm, first_pos, nq, heads, dim, sc, "select_batch 4x128");

        // FlashNext graph capture passes max_pos = context - 1 with tokens up to 16, so (max_pos + tokens) / ratio
        // can exceed scratch.max_blocks; select_batch_dpos must clamp blocks to scratch.max_blocks (matching CUDA)
        // without reading past the scored row.
        DevBuf<int> d_big_pos(1);
        d_big_pos.upload({200});
        const auto clamped = ix.select_batch_dpos(dq.p, dqnorm.p, d_big_pos.p, sc.max_blocks * ratio + 8, 1, sc, nullptr);
        ck(cudaDeviceSynchronize(), "select_batch_dpos clamped");
        const auto ref200 = ix.select(dq.p, dqnorm.p, 200, nullptr);
        ck(cudaDeviceSynchronize(), "select ref200");
        require(clamped.width == ref200.width &&
                    download_vec(clamped.positions, size_t(clamped.width)) == download_vec(ref200.positions, size_t(ref200.width)) &&
                    download_vec(clamped.valid, size_t(clamped.width)) == download_vec(ref200.valid, size_t(ref200.width)),
                "select_batch_dpos clamped to scratch.max_blocks must match select()");

        // full() segmented radix sort path (top_k > 4096 -> need_cap > 1024 -> promotes lean -> full())
        const int big_cells = 4400, big_top_k = 4200, big_nq = 3, big_fp = big_cells - big_nq;
        DevBuf<float> dk_big(size_t(big_cells) * dim), dq_big(size_t(big_nq) * heads * dim);
        dk_big.upload(rand_f32(rng, size_t(big_cells) * dim, 0.5f));
        dq_big.upload(rand_f32(rng, size_t(big_nq) * heads * dim, 0.5f));
        tqllm_cuda::QsaIndexer ix_big(big_cells, ratio, big_top_k, heads, dim, rot, theta, eps);
        ix_big.append(dk_big.p, big_cells, dknorm.p, nullptr);
        tqllm_cuda::QsaBatchScratch sc_big(big_nq, big_cells, ratio, big_top_k);
        require(sc_big.lean, "expected lean before full()");
        verify_batch_vs_single(ix_big, dq_big, dqnorm, big_fp, big_nq, heads, dim, sc_big, "select_batch full()");
        require(!sc_big.lean, "need_cap > 1024 must promote scratch to full()");

        // Non-4x128 shape (heads=2, dim=64 -> routed to radix_sort_u64_desc)
        const int g_heads = 2, g_dim = 64, g_rot = 32;
        DevBuf<float> dkn2(g_dim), dqn2(g_dim), dk2(size_t(120) * g_dim), dq2(size_t(4) * g_heads * g_dim);
        dkn2.upload(rand_f32(rng, g_dim, 0.5f));
        dqn2.upload(rand_f32(rng, g_dim, 0.5f));
        dk2.upload(rand_f32(rng, size_t(120) * g_dim, 0.5f));
        dq2.upload(rand_f32(rng, size_t(4) * g_heads * g_dim, 0.5f));
        tqllm_cuda::QsaIndexer ix2(128, ratio, 32, g_heads, g_dim, g_rot, theta, eps);
        ix2.append(dk2.p, 120, dkn2.p, nullptr);
        tqllm_cuda::QsaBatchScratch sc2(4, 128, ratio, 32);
        verify_batch_vs_single(ix2, dq2, dqn2, 116, 4, g_heads, g_dim, sc2, "select_batch non-4x128");
    }

    // 5d. select_batch_tree_dpos crossing TWO block boundaries (pos0=19, depth up to 4 -> blocks 4 [16..19] & 5 [20..23])
    {
        const int max_cells = 128, pos0 = 19, top_k = 16, ntree = 6;
        // Tree: 0(dep=0,par=-1) -> 1(1,0) -> 2(2,1) -> 3(3,2) -> 5(4,3); and branch 4(1,0)
        const std::vector<int> dep = {0, 1, 2, 3, 1, 4};
        const std::vector<int> par = {-1, 0, 1, 2, 0, 3};
        const auto hprefix = rand_f32(rng, size_t(pos0) * dim, 0.5f);
        const auto hsaved = rand_f32(rng, size_t(ntree) * dim, 0.5f);
        const auto hq = rand_f32(rng, size_t(ntree) * heads * dim, 0.5f);
        DevBuf<float> dpref(hprefix.size()), dsaved(hsaved.size()), dq(hq.size());
        DevBuf<int> d_pos(1), d_dep(ntree), d_par(ntree);
        dpref.upload(hprefix); dsaved.upload(hsaved); dq.upload(hq);
        d_pos.upload({pos0}); d_dep.upload(dep); d_par.upload(par);

        tqllm_cuda::QsaIndexer ix(max_cells, ratio, top_k, heads, dim, rot, theta, eps);
        ix.append(dpref.p, pos0, dknorm.p, nullptr);
        tqllm_cuda::QsaBatchScratch sc(ntree, max_cells, ratio, top_k);
        const auto tres = ix.select_batch_tree_dpos(dq.p, dqnorm.p, dsaved.p, d_pos.p, d_dep.p, d_par.p,
                                                    dknorm.p, pos0, ntree, sc, nullptr);
        ck(cudaDeviceSynchronize(), "select_batch_tree_dpos");
        const auto tp = download_vec(tres.positions, size_t(ntree) * tres.width);
        const auto tv = download_vec(tres.valid, size_t(ntree) * tres.width);

        for (int node : {4, 5}) {
            std::vector<int> path;
            for (int a = node; a >= 0; a = par[a]) path.push_back(a);
            std::reverse(path.begin(), path.end());
            std::vector<float> lin_k = hprefix;
            for (int a : path) lin_k.insert(lin_k.end(), hsaved.begin() + size_t(a) * dim, hsaved.begin() + size_t(a + 1) * dim);
            DevBuf<float> dlin(lin_k.size());
            dlin.upload(lin_k);
            tqllm_cuda::QsaIndexer ref_ix(max_cells, ratio, top_k, heads, dim, rot, theta, eps);
            ref_ix.append(dlin.p, int(lin_k.size() / dim), dknorm.p, nullptr);
            const int qpos = pos0 + dep[node];
            const auto rsel = ref_ix.select(dq.p + size_t(node) * heads * dim, dqnorm.p, qpos, nullptr);
            ck(cudaDeviceSynchronize(), "tree ref linear select");
            const auto rp = download_vec(rsel.positions, size_t(rsel.width));
            const auto rv = download_vec(rsel.valid, size_t(rsel.width));
            for (int i = 0; i < rsel.width; ++i) {
                const int got_p = tp[size_t(node) * tres.width + i];
                const uint8_t got_v = tv[size_t(node) * tres.width + i];
                const int exp_p = rp[i] < pos0 ? rp[i] : (pos0 + path[size_t(rp[i] - pos0)]);
                require(got_v == rv[i] && (!rv[i] || got_p == exp_p),
                        "tree_dpos mismatch node=" + std::to_string(node) + " i=" + std::to_string(i));
            }
        }
    }
}

// 6. qsa_project, qsa_gather_rows, QsaGather (list + 3-level scan + 4-way LRU + asymmetric rows + shared shrink)
void test_gather_project_and_lru() {
    std::mt19937 rng(707);

    // 6a. qsa_project (n=1 vs n=6 bit-identical + vs CPU)
    {
        const int hidden = 512, rows = 20, r0 = 7, n = 6;
        std::vector<__half> hx(size_t(n) * hidden), hw(size_t(r0 + rows + 4) * hidden);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (auto & v : hx) v = __float2half_rn(ud(rng));
        for (auto & v : hw) v = __float2half_rn(ud(rng));
        DevBuf<__half> dx(hx.size()), dw(hw.size());
        DevBuf<float> dyn(size_t(n) * rows), dy1(rows);
        dx.upload(hx); dw.upload(hw);
        tqllm_cuda::qsa_project(dx.p, dw.p, dyn.p, r0, rows, n, hidden, nullptr);
        tqllm_cuda::qsa_project(dx.p + size_t(3) * hidden, dw.p, dy1.p, r0, rows, 1, hidden, nullptr);
        ck(cudaDeviceSynchronize(), "qsa_project");
        const auto hyn = dyn.download(), hy1 = dy1.download();
        std::vector<float> hyn3(hyn.begin() + size_t(3) * rows, hyn.begin() + size_t(4) * rows);
        require(eq_bits(hy1, hyn3), "qsa_project row-3 alone vs batch-6 not bit-identical");
        for (int r = 0; r < rows; ++r) {
            double ref = 0.0;
            for (int j = 0; j < hidden; ++j) ref += double(__half2float(hx[size_t(3) * hidden + j])) * double(__half2float(hw[size_t(r0 + r) * hidden + j]));
            require(std::isfinite(hy1[r]) && std::fabs(double(hy1[r]) - ref) < 1e-3, "qsa_project CPU mismatch");
        }
    }

    // 6b. qsa_gather_rows (8-byte uint2 path + 16-byte uint4 path with row-distinct byte patterns)
    for (int rb : {24, 512}) {
        const int cells = 64, count = 17;
        std::vector<uint8_t> hplane(size_t(cells) * rb);
        for (size_t i = 0; i < hplane.size(); ++i) hplane[i] = uint8_t((i * 29 + (i / size_t(rb)) * 17 + 7) & 0xff);
        std::vector<int32_t> hpos(count);
        for (int i = 0; i < count; ++i) hpos[i] = (i * 11 + 3) % cells;
        DevBuf<uint8_t> dplane(hplane.size()), dout(size_t(count) * rb);
        DevBuf<int32_t> dp(count);
        dplane.upload(hplane); dp.upload(hpos);
        tqllm_cuda::qsa_gather_rows(dplane.p, dp.p, count, rb, dout.p, nullptr);
        ck(cudaDeviceSynchronize(), "qsa_gather_rows");
        const auto got = dout.download();
        for (int i = 0; i < count; ++i) {
            require(std::memcmp(&got[size_t(i) * rb], &hplane[size_t(hpos[i]) * rb], size_t(rb)) == 0,
                    "qsa_gather_rows mismatch rb=" + std::to_string(rb));
        }
    }

    // 6c. QsaGather: list & 3-level recursive scan (cells=70000 > 65536) + attention bit-identity
    for (bool scan : {false, true}) {
        tqllm_cuda::qsa_gather_set_scan(scan);
        const int cells = 70000, kvh = 2, heads = 16, dim = 256, tokens = 3, width = 256;
        const size_t r_elems = size_t(kvh) * dim;
        const size_t rb = r_elems * 2u;
        std::vector<__nv_bfloat16> hk(size_t(cells) * r_elems), hv(size_t(cells) * r_elems);
        for (size_t i = 0; i < hk.size(); i += 17) {
            hk[i] = __float2bfloat16_rn(float(int((i * 13) % 197) - 98) / 41.f);
            hv[i] = __float2bfloat16_rn(float(int((i * 31) % 181) - 90) / 43.f);
        }
        std::vector<int32_t> hpos(size_t(tokens) * width);
        std::vector<uint8_t> hval(hpos.size());
        const int first = cells - tokens;
        for (int t = 0; t < tokens; ++t) {
            for (int w = 0; w < width; ++w) {
                hpos[size_t(t) * width + w] = (w == 5) ? -1 : ((w == 7) ? first + t + 1 : (w * 271 + t * 13) % (first + t));
                hval[size_t(t) * width + w] = (w % 9 != 0) ? 1 : 0;
            }
        }
        DevBuf<__nv_bfloat16> dk(hk.size()), dv(hv.size());
        DevBuf<int32_t> dp(hpos.size());
        DevBuf<uint8_t> dval(hval.size());
        dk.upload(hk); dv.upload(hv); dp.upload(hpos); dval.upload(hval);
        tqllm_cuda::QsaGather g(cells, rb);
        g.run(dp.p, dval.p, tokens, width, first, dk.p, dv.p, nullptr);
        ck(cudaDeviceSynchronize(), "QsaGather 70k");

        const auto hq = rand_f32(rng, size_t(tokens) * heads * dim, 0.2f);
        DevBuf<float> dq(hq.size()), o1(hq.size()), o2(hq.size());
        dq.upload(hq);
        tqllm_cuda::qsa_attention_direct(dq.p, dk.p, dv.p, {dp.p, dval.p, width}, o1.p, tokens, first, heads, kvh, dim, nullptr);
        tqllm_cuda::qsa_attention_direct(dq.p, static_cast<const __nv_bfloat16 *>(g.keys()),
                                         static_cast<const __nv_bfloat16 *>(g.values()),
                                         {g.positions(), dval.p, width}, o2.p, tokens, tokens * width + 1,
                                         heads, kvh, dim, nullptr);
        ck(cudaDeviceSynchronize(), "QsaGather attn parity");
        require(eq_bits(o1.download(), o2.download()),
                std::string("QsaGather attention bit mismatch scan=") + (scan ? "1" : "0"));
    }
    // Exact 1-level (<=256), 2-level (257..65536), and 3-level (>=65537) recursive exclusive-sum boundaries + growth.
    {
        tqllm_cuda::qsa_gather_set_scan(true);
        const int max_c = 65537;
        const size_t rb = 64u;
        std::vector<uint8_t> hk_b(size_t(max_c) * rb), hv_b(size_t(max_c) * rb);
        for (int c = 0; c < max_c; ++c) {
            const uint32_t tag_k = uint32_t(c) * 2654435761u + 17u;
            const uint32_t tag_v = uint32_t(c) * 2246822519u + 31u;
            std::memcpy(&hk_b[size_t(c) * rb], &tag_k, 4);
            std::memcpy(&hv_b[size_t(c) * rb], &tag_v, 4);
        }
        DevBuf<uint8_t> dk_b(hk_b.size()), dv_b(hv_b.size());
        dk_b.upload(hk_b);
        dv_b.upload(hv_b);
        tqllm_cuda::QsaGather g_grow(128, rb);
        auto check_scan_cells = [&](tqllm_cuda::QsaGather & g, int cells) {
            const int tokens = 2, width = std::min(128, cells), first = cells - 1;
            std::vector<int32_t> hp(size_t(tokens) * width);
            std::vector<uint8_t> hv_m(hp.size(), 1);
            std::vector<uint8_t> used(size_t(cells), 0);
            for (int t = 0; t < tokens; ++t) {
                for (int w = 0; w < width; ++w) {
                    const int p = (w == 0) ? 0 : (w == 1) ? (first + t - 1) : ((w * 257 + t * 19) % (first + t));
                    hp[size_t(t) * width + w] = p;
                    hv_m[size_t(t) * width + w] = (w % 11 != 0) ? 1 : 0;
                    if (hv_m[size_t(t) * width + w]) used[size_t(p)] = 1;
                }
            }
            int expected_rows = 0;
            std::vector<int32_t> cell_to_row(size_t(cells), -1);
            for (int c = 0; c < cells; ++c) if (used[size_t(c)]) cell_to_row[size_t(c)] = expected_rows++;
            DevBuf<int32_t> dp(hp.size());
            DevBuf<uint8_t> dm(hv_m.size());
            dp.upload(hp);
            dm.upload(hv_m);
            g.run(dp.p, dm.p, tokens, width, first, dk_b.p, dv_b.p, nullptr);
            ck(cudaDeviceSynchronize(), "QsaGather scan boundary");
            const auto got_pos = download_vec(g.positions(), hp.size());
            const auto got_k = download_vec(static_cast<const uint8_t *>(g.keys()), size_t(expected_rows) * rb);
            const auto got_v = download_vec(static_cast<const uint8_t *>(g.values()), size_t(expected_rows) * rb);
            for (size_t i = 0; i < hp.size(); ++i) {
                const int exp = hv_m[i] ? cell_to_row[size_t(hp[i])] : -1;
                require(got_pos[i] == exp, "scan boundary compact index mismatch cells=" + std::to_string(cells));
                if (exp >= 0) {
                    require(std::memcmp(&got_k[size_t(exp) * rb], &hk_b[size_t(hp[i]) * rb], 4) == 0 &&
                            std::memcmp(&got_v[size_t(exp) * rb], &hv_b[size_t(hp[i]) * rb], 4) == 0,
                            "scan boundary row bytes mismatch cells=" + std::to_string(cells));
                }
            }
        };
        for (int cells : {256, 257, 65536, 65537}) {
            tqllm_cuda::QsaGather g_exact(cells, rb);
            check_scan_cells(g_exact, cells);
            check_scan_cells(g_grow, cells);
        }
        check_scan_cells(g_grow, 128);
        tqllm_cuda::qsa_gather_set_scan(false);
    }
    tqllm_cuda::qsa_gather_set_scan(false);

    // 6d. 4-way LRU host-KV cache (both list and scan modes): eviction, non-pow2 sets, rewrite invalidation, shrink_shared
    {
        const size_t k_rb = 544, v_rb = 288;
        const int cells = 20000;
        HostMapped hk(size_t(cells) * k_rb), hv(size_t(cells) * v_rb);
        auto * kbytes = static_cast<uint8_t *>(hk.h);
        auto * vbytes = static_cast<uint8_t *>(hv.h);
        for (size_t i = 0; i < hk.bytes; ++i) kbytes[i] = uint8_t((i * 37 + 11) & 0xff);
        for (size_t i = 0; i < hv.bytes; ++i) vbytes[i] = uint8_t((i * 53 + 7) & 0xff);

        for (bool scan : {false, true}) {
            tqllm_cuda::qsa_gather_set_scan(scan);
            tqllm_cuda::QsaGather glru(cells, k_rb, v_rb, 4, 8);
            auto run_set = [&](std::initializer_list<int32_t> cs, int written_from = INT_MAX) {
                std::vector<int32_t> pos(cs);
                std::vector<uint8_t> val(pos.size(), 1);
                DevBuf<int32_t> dp(pos.size());
                DevBuf<uint8_t> dv(val.size());
                dp.upload(pos); dv.upload(val);
                const auto a = glru.stats();
                glru.run(dp.p, dv.p, 1, int(pos.size()), 19000, hk.d, hv.d, nullptr, 18000, written_from);
                ck(cudaDeviceSynchronize(), "lru step");
                const auto b = glru.stats();
                return std::pair<uint64_t, uint64_t>{b.host_rows - a.host_rows, b.cache_hits - a.cache_hits};
            };
            run_set({400, 300, 200, 100});
            auto r4 = run_set({400, 300, 200, 100});
            require(r4.first == 4 && r4.second == 4, "4-way cache fill hits");
            run_set({400}); run_set({200}); run_set({100});
            run_set({500});  // evicts 300 (LRU)
            auto rkept = run_set({400, 200, 100, 500});
            require(rkept.first == 4 && rkept.second == 4, "4-way LRU evicted wrong way");
            kbytes[size_t(400) * k_rb] ^= 0xFFu;
            run_set({400}, 400);
            const auto j = download_vec(glru.positions(), 1)[0];
            const auto got_b = download_vec(static_cast<const uint8_t *>(glru.keys()) + size_t(j) * k_rb, 1)[0];
            require(got_b == kbytes[size_t(400) * k_rb], "rewrite invalidation failed");
        }
        tqllm_cuda::qsa_gather_set_scan(false);

        std::vector<int32_t> same_set_5;
        for (int c = 0; c < 1000 && same_set_5.size() < 4; ++c) {
            if (tqllm_cuda::qsa_cache_set(c, 5) == 2) same_set_5.push_back(c);
        }
        require(same_set_5.size() == 4, "found 4 cells for set 2 of 5");
        tqllm_cuda::QsaGather g5(cells, k_rb, v_rb, 20, 16);
        DevBuf<int32_t> dp5(4);
        DevBuf<uint8_t> dv5(4);
        dp5.upload(same_set_5);
        dv5.upload(std::vector<uint8_t>(4, 1));
        g5.run(dp5.p, dv5.p, 1, 4, 19000, hk.d, hv.d, nullptr, 18000);
        ck(cudaDeviceSynchronize(), "g5 warm");
        const auto s0 = g5.stats();
        g5.run(dp5.p, dv5.p, 1, 4, 19000, hk.d, hv.d, nullptr, 18000);
        ck(cudaDeviceSynchronize(), "g5 hit");
        const auto s1 = g5.stats();
        require(s1.host_rows - s0.host_rows == 4 && s1.cache_hits - s0.cache_hits == 4,
                "non-pow2 qsa_cache_set_dev mismatch");

        tqllm_cuda::QsaGather gs(cells, k_rb, v_rb, 64, 1024, true);
        gs.run(dp5.p, dv5.p, 1, 4, 19000, hk.d, hv.d, nullptr, 18000);
        ck(cudaDeviceSynchronize(), "shared gather");
        require(tqllm_cuda::QsaGather::shared_rows() >= 1024, "shared_rows grown");
        const size_t freed = tqllm_cuda::QsaGather::shrink_shared(64);
        require(freed > 0 && tqllm_cuda::QsaGather::shared_rows() == 64, "shrink_shared failed");
    }
}

// 7. End-to-end HIP graph capture & dynamic d_pos replay (append_dpos + select_batch_dpos + gather + attention
//    + cold splits=1 quantized capture + post-replay cache invalidation)
void test_hip_graph_capture_and_replay() {
    std::mt19937 rng(808);
    const int ratio = 4, idx_heads = 4, idx_dim = 128, idx_rot = 64;
    const int attn_heads = 16, kvh = 2, attn_dim = 256;
    const int max_cells = 512, top_k = 32;
    const float theta = 1000000.0f, eps = 1e-6f;

    const auto hknorm = rand_f32(rng, idx_dim, 0.5f);
    const auto hqnorm = rand_f32(rng, idx_dim, 0.5f);
    const auto hk_idx = rand_f32(rng, size_t(max_cells) * idx_dim, 0.5f);
    const auto hq_idx = rand_f32(rng, size_t(idx_heads) * idx_dim, 0.5f);
    const auto hkv_k = rand_bf16(rng, size_t(max_cells) * kvh * attn_dim, 1.0f);
    const auto hkv_v = rand_bf16(rng, size_t(max_cells) * kvh * attn_dim, 1.0f);
    const auto hq_attn = rand_f32(rng, size_t(attn_heads) * attn_dim, 0.25f);

    DevBuf<float> dknorm(idx_dim), dqnorm(idx_dim), dk_idx(hk_idx.size()), dq_idx(hq_idx.size()),
        dq_attn(hq_attn.size()), dk_step(idx_dim), dout_g(hq_attn.size()), dout_e(hq_attn.size());
    DevBuf<__nv_bfloat16> dk_kv(hkv_k.size()), dv_kv(hkv_v.size());
    DevBuf<int> d_pos(1);
    dknorm.upload(hknorm); dqnorm.upload(hqnorm); dk_idx.upload(hk_idx); dq_idx.upload(hq_idx);
    dq_attn.upload(hq_attn); dk_kv.upload(hkv_k); dv_kv.upload(hkv_v);

    tqllm_cuda::QsaIndexer ix(max_cells, ratio, top_k, idx_heads, idx_dim, idx_rot, theta, eps);
    ix.append(dk_idx.p, 120, dknorm.p, nullptr);
    ix.reserve_dpos(4, nullptr);
    ix.prepare_rope(max_cells, nullptr);
    tqllm_cuda::QsaBatchScratch sc(1, max_cells, ratio, top_k);
    const size_t row_bytes = size_t(kvh) * attn_dim * 2u;
    tqllm_cuda::QsaGather gather(max_cells, row_bytes, 128, sc.width_cap);
    gather.reset_cache(dk_kv.p, nullptr);

    // Explicitly reserve split scratch before capture on a fresh stream (no reliance on earlier tests).
    tqllm_cuda::qsa_reserve_split_scratch();
    StreamGuard st;

    // Capture full decode step (append_dpos + select_batch_dpos + gather + attention) on dynamic *d_pos.
    d_pos.upload({120});
    tqllm::GraphExec exec(tqllm::instantiate_graph(tqllm::capture_graph(st.s, [&] {
        ix.append_dpos(dk_step.p, 1, dknorm.p, d_pos.p, max_cells - 4, st.s);
        const auto sel = ix.select_batch_dpos(dq_idx.p, dqnorm.p, d_pos.p, max_cells - 4, 1, sc, st.s);
        gather.run(sel.positions, sel.valid, 1, sel.width, max_cells - 1, dk_kv.p, dv_kv.p, st.s, 100, 120, d_pos.p, 1);
        tqllm_cuda::qsa_attention_direct(dq_attn.p, static_cast<const __nv_bfloat16 *>(gather.keys()),
                                         static_cast<const __nv_bfloat16 *>(gather.values()),
                                         {gather.positions(), sel.valid, sel.width}, dout_g.p,
                                         1, sel.width + 1, attn_heads, kvh, attn_dim, st.s);
    })));
    // Restore logical size_ to 120 (capture ran on device only during replay).
    ix.truncate(120);

    // Replay sequentially at positions 120..124 (crossing a ratio=4 block boundary inside the same captured graph).
    tqllm_cuda::QsaIndexer ref_ix(max_cells, ratio, top_k, idx_heads, idx_dim, idx_rot, theta, eps);
    ref_ix.append(dk_idx.p, 120, dknorm.p, nullptr);
    for (int pos = 120; pos <= 124; ++pos) {
        std::vector<float> step_k(hk_idx.begin() + size_t(pos) * idx_dim, hk_idx.begin() + size_t(pos + 1) * idx_dim);
        dk_step.upload(step_k);
        d_pos.upload({pos});
        ck(cudaGraphLaunch(exec.get(), st.s), "graph launch");
        ck(cudaStreamSynchronize(st.s), "graph sync");
        ix.advance_dpos(1);
        const auto hg = dout_g.download();

        ref_ix.append(dk_step.p, 1, dknorm.p, st.s);
        const auto esel = ref_ix.select(dq_idx.p, dqnorm.p, pos, st.s);
        tqllm_cuda::qsa_attention_direct(dq_attn.p, dk_kv.p, dv_kv.p, esel, dout_e.p,
                                         1, pos + 1, attn_heads, kvh, attn_dim, st.s);
        ck(cudaStreamSynchronize(st.s), "eager sync");
        require(eq_bits(hg, dout_e.download()), "HIP graph replay diverged at pos=" + std::to_string(pos));
    }

    // Cold quantized decode capture with splits=1 on a fresh stream after qsa_reserve_split_scratch()
    {
        SplitModeGuard sm(1, true);
        tqllm_cuda::qsa_reserve_split_scratch();
        DevBuf<tqllm_cuda::Q8KV256> dk_q8(size_t(max_cells) * kvh), dv_q8(size_t(max_cells) * kvh);
        tqllm_cuda::qsa_quantize_kv(dk_kv.p, dv_kv.p, dk_q8.p, dv_q8.p, kvh, attn_dim, max_cells, 0,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, nullptr);
        ck(cudaDeviceSynchronize(), "quantize for cold capture");
        DevBuf<int32_t> dp_q(32);
        DevBuf<uint8_t> dv_q(32);
        std::vector<int32_t> hp(32);
        std::iota(hp.begin(), hp.end(), 0);
        dp_q.upload(hp);
        dv_q.upload(std::vector<uint8_t>(32, 1));
        StreamGuard st_cold;
        const auto * fq8 = tqllm::kv_format("qsa-q8");
        tqllm::GraphExec qexec(tqllm::instantiate_graph(tqllm::capture_graph(st_cold.s, [&] {
            fq8->attend_selected({dk_q8.p, dv_q8.p, dq_attn.p, dout_g.p, dp_q.p, dv_q.p, 32, 1, 128,
                                  attn_heads, kvh, attn_dim, nullptr, nullptr, st_cold.s});
        })));
        ck(cudaGraphLaunch(qexec.get(), st_cold.s), "cold splits=1 replay");
        ck(cudaStreamSynchronize(st_cold.s), "cold splits=1 sync");
    }

    // Captured split-scratch pinning against LRU eviction (both cold-captured and warm-then-captured streams):
    // capture decode graphs on two streams, churn 9 other streams past kMaxBoundPerDevice, allocate and poison
    // same-sized buffers to detect any freed-buffer reuse, then replay both graphs and verify bit-exact parity.
    {
        SplitModeGuard sm(4, true);
        DevBuf<int32_t> dp_p(32);
        DevBuf<uint8_t> dv_p(32);
        std::vector<int32_t> hp(32);
        std::iota(hp.begin(), hp.end(), 0);
        dp_p.upload(hp);
        dv_p.upload(std::vector<uint8_t>(32, 1));

        DevBuf<float> dout_ref(hq_attn.size()), dout_c1(hq_attn.size()), dout_c2(hq_attn.size());
        StreamGuard st_warm, st_cold;
        // Stream 1: warm eagerly first (bound with captured=false), then capture (must flip captured=true).
        tqllm_cuda::qsa_attention_direct(dq_attn.p, dk_kv.p, dv_kv.p, {dp_p.p, dv_p.p, 32}, dout_ref.p,
                                         1, 128, attn_heads, kvh, attn_dim, st_warm.s);
        ck(cudaStreamSynchronize(st_warm.s), "pin warm eager");
        const auto ref = dout_ref.download();

        tqllm::GraphExec exec_warm(tqllm::instantiate_graph(tqllm::capture_graph(st_warm.s, [&] {
            tqllm_cuda::qsa_attention_direct(dq_attn.p, dk_kv.p, dv_kv.p, {dp_p.p, dv_p.p, 32}, dout_c1.p,
                                             1, 128, attn_heads, kvh, attn_dim, st_warm.s);
        })));

        // Stream 2: capture cold (newly bound with captured=true via qsa_reserve_split_scratch).
        tqllm_cuda::qsa_reserve_split_scratch();
        tqllm::GraphExec exec_cold(tqllm::instantiate_graph(tqllm::capture_graph(st_cold.s, [&] {
            tqllm_cuda::qsa_attention_direct(dq_attn.p, dk_kv.p, dv_kv.p, {dp_p.p, dv_p.p, 32}, dout_c2.p,
                                             1, 128, attn_heads, kvh, attn_dim, st_cold.s);
        })));

        // Run split attention on 9 other streams to drive pool eviction past kMaxBoundPerDevice (8).
        DevBuf<float> dout_churn(hq_attn.size());
        for (int i = 0; i < 9; ++i) {
            StreamGuard st_other;
            tqllm_cuda::qsa_attention_direct(dq_attn.p, dk_kv.p, dv_kv.p, {dp_p.p, dv_p.p, 32}, dout_churn.p,
                                             1, 128, attn_heads, kvh, attn_dim, st_other.s);
            ck(cudaStreamSynchronize(st_other.s), "pin churn stream");
        }

        // Allocate and poison same-sized buffers (kQsaSplitPart floats) so any wrongly freed scratch is overwritten.
        constexpr size_t kSplitPartFloats = size_t(16) * 32 * 16 * (256 + 2);
        DevBuf<float> poison1(kSplitPartFloats), poison2(kSplitPartFloats);
        ck(cudaMemset(poison1.p, 0xFF, kSplitPartFloats * sizeof(float)), "poison1 memset");
        ck(cudaMemset(poison2.p, 0xFF, kSplitPartFloats * sizeof(float)), "poison2 memset");
        ck(cudaMemset(dout_c1.p, 0, hq_attn.size() * sizeof(float)), "clear dout_c1");
        ck(cudaMemset(dout_c2.p, 0, hq_attn.size() * sizeof(float)), "clear dout_c2");
        ck(cudaDeviceSynchronize(), "pin poison sync");

        ck(cudaGraphLaunch(exec_warm.get(), st_warm.s), "pin warm replay");
        ck(cudaGraphLaunch(exec_cold.get(), st_cold.s), "pin cold replay");
        ck(cudaStreamSynchronize(st_warm.s), "pin warm replay sync");
        ck(cudaStreamSynchronize(st_cold.s), "pin cold replay sync");
        require(eq_bits(dout_c1.download(), ref), "warm-then-captured graph scratch was evicted before replay");
        require(eq_bits(dout_c2.download(), ref), "cold-captured graph scratch was evicted before replay");
    }

    // Rewrite-after-replay cache invalidation
    std::vector<__nv_bfloat16> hkv_k2 = hkv_k;
    for (size_t i = size_t(17) * kvh * attn_dim; i < size_t(18) * kvh * attn_dim; ++i) {
        hkv_k2[i] = __float2bfloat16_rn(9.5f);
    }
    dk_kv.upload(hkv_k2);
    DevBuf<int32_t> dp1(1);
    DevBuf<uint8_t> dv1(1);
    dp1.upload({17});
    dv1.upload({1});
    d_pos.upload({124});
    gather.run(dp1.p, dv1.p, 1, 1, 125, dk_kv.p, dv_kv.p, st.s, 100, 17, d_pos.p, 1);
    ck(cudaStreamSynchronize(st.s), "post-replay rewrite");
    const int32_t slot = download_vec(gather.positions(), 1)[0];
    require(slot >= 0, "rewritten cell 17 mapped");
    const auto got_row = download_vec(static_cast<const uint8_t *>(gather.keys()) + size_t(slot) * row_bytes, row_bytes);
    require(std::memcmp(got_row.data(), &hkv_k2[size_t(17) * kvh * attn_dim], row_bytes) == 0,
            "post-replay rewrite served stale cached row");
}

}  // namespace

int main() {
    if (tqllm::hip_select_wave32_device() < 0) {
        std::printf("SKIP: no supported wave32 RDNA3/RDNA4 HIP device available\n");
        return 77;
    }
    const struct { const char * name; void (*fn)(); } tests[] = {
        {"kv_registry_and_metadata", test_kv_registry_and_metadata},
        {"norm_rope", test_norm_rope},
        {"qsa_quant_and_attention", test_qsa_quant_and_attention},
        {"qsa_scoring_topk_and_sort", test_qsa_scoring_topk_and_sort},
        {"raw_key_cache_and_indexer", test_raw_key_cache_and_indexer},
        {"gather_project_and_lru", test_gather_project_and_lru},
        {"hip_graph_capture_and_replay", test_hip_graph_capture_and_replay},
    };
    int failed = 0;
    for (const auto & t : tests) {
        try {
            t.fn();
            std::printf("PASS %s\n", t.name);
        } catch (const std::exception & e) {
            ++failed;
            std::printf("FAIL %s: %s\n", t.name, e.what());
            (void) cudaGetLastError();
        }
    }
    std::printf("%d of %zu tests failed\n", failed, sizeof(tests) / sizeof(tests[0]));
    return failed ? 1 : 0;
}
