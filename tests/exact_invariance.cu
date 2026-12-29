// Multi-quant width and history invariance audit gate (Step S1b + Slice 2).
// Fast GPU CTest target (< 2s) testing registered WeightFormat codecs on [512 x 2048]:
//   1. History / cache-state invariance: n=1 and n=4 before and after 32 random interfering calls (HARD FAIL on any diff).
//   2. n=1 repeatability across 100 iterations (HARD FAIL on any diff).
//   3. Verify-width invariance audit: n=1 vs column k of n=2, 4, 8, 16 (bit-exact diff count + max BF16 ULP scoreboard).
#include "formats/weight/weight_format.hpp"
#include "formats/weight/dequant.hpp"
#include "formats/weight/quant_kernels.cuh"
#include "experts/moe_kernels.cuh"
#include "core/device_caps.hpp"
#include "core/fitq_mat.hpp"
#include "core/gguf.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kRows = 512;
constexpr int kCols = 2048;
constexpr int kMaxN = 16;

static void check_cuda(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static int bf16_ulp(uint16_t a, uint16_t b) {
    auto ord = [](uint16_t v) -> int { return (v & 0x8000u) ? -int(v & 0x7fffu) : int(v); };
    return std::abs(ord(a) - ord(b));
}

static uint8_t fitq2_type_to_code(uint32_t type) {
    switch (type) {
        case tqllm::GGML_FITQ2_FQ0P5:  return tqllm::kFitqCodeFq0p5;
        case tqllm::GGML_FITQ2_FQ0P75: return tqllm::kFitqCodeFq0p75;
        case tqllm::GGML_FITQ2_FQ1:    return tqllm::kFitqCodeFq1;
        case tqllm::GGML_FITQ2_FQ1P25: return tqllm::kFitqCodeFq1p25;
        case tqllm::GGML_FITQ2_FQ1P5:  return tqllm::kFitqCodeFq1p5;
        case tqllm::GGML_FITQ2_FQ1P75: return tqllm::kFitqCodeFq1p75;
        case tqllm::GGML_FITQ2_FQ2:    return tqllm::kFitqCodeFq2;
        case tqllm::GGML_FITQ2_FQ2P5:  return tqllm::kFitqCodeFq2p5;
        case tqllm::GGML_FITQ2_FQ3:    return tqllm::kFitqCodeFq3;
        case tqllm::GGML_FITQ2_FQ3P5:  return tqllm::kFitqCodeFq3p5;
        case tqllm::GGML_FITQ2_FQ4:    return tqllm::kFitqCodeFq4;
        case tqllm::GGML_FITQ2_FQ4P5:  return tqllm::kFitqCodeFq4p5;
        case tqllm::GGML_FITQ2_FQ5:    return tqllm::kFitqCodeFq5;
        case tqllm::GGML_FITQ2_FQ5P5:  return tqllm::kFitqCodeFq5p5;
        case tqllm::GGML_FITQ2_FQ6:    return tqllm::kFitqCodeFq6;
        case tqllm::GGML_FITQ2_PLAIN8: return tqllm::kFitqCodePlain8;
        default: throw std::invalid_argument("unknown FITQ 2.0 GGUF type");
    }
}

static std::vector<char> make_raw_matrix(uint32_t type, int rows, int cols, std::mt19937 & rng) {
    if (type == tqllm::GGML_BF16 || type == tqllm::GGML_F16) {
        std::normal_distribution<float> nd(0.f, 0.05f);
        std::vector<char> raw(size_t(rows) * cols * 2);
        for (size_t i = 0; i < size_t(rows) * cols; ++i) {
            if (type == tqllm::GGML_BF16) {
                const uint16_t b = f32_to_bf16_bits(nd(rng));
                std::memcpy(raw.data() + i * 2, &b, 2);
            } else {
                const __half h = __float2half_rn(nd(rng));
                std::memcpy(raw.data() + i * 2, &h, 2);
            }
        }
        return raw;
    }
    if (type == tqllm::GGML_MXFP8) {
        std::uniform_int_distribution<int> byte_dist(0, 0x3B);
        std::uniform_int_distribution<int> exp_dist(0x76, 0x7E);
        const size_t data_bytes = size_t(rows) * cols;
        const size_t scale_bytes = size_t(rows) * (cols / 32);
        std::vector<char> raw(data_bytes + scale_bytes);
        for (size_t i = 0; i < data_bytes; ++i) raw[i] = char(byte_dist(rng));
        for (size_t i = 0; i < scale_bytes; ++i) raw[data_bytes + i] = char(exp_dist(rng));
        return raw;
    }
    if (type == tqllm::GGML_FP8T) {
        const int nb = cols / 128;
        std::uniform_int_distribution<int> byte_dist(0, 0x3B);
        std::vector<char> raw(size_t(rows) * nb * 132);
        for (int r = 0; r < rows; ++r) {
            const float row_scale = 0.25f + 0.01f * float(r % 13);
            for (int b = 0; b < nb; ++b) {
                char * blk = raw.data() + (size_t(r) * nb + b) * 132;
                std::memcpy(blk, &row_scale, 4);
                for (int j = 4; j < 132; ++j) blk[j] = char(byte_dist(rng));
            }
        }
        return raw;
    }
    if (type == tqllm::GGML_NVFP4G) {
        const int nb = cols / 128;
        std::uniform_int_distribution<int> byte_dist(0, 0x3B);
        std::vector<char> raw(size_t(rows) * nb * 76);
        for (int r = 0; r < rows; ++r) {
            const float row_scale = 0.25f + 0.01f * float(r % 13);
            for (int b = 0; b < nb; ++b) {
                char * blk = raw.data() + (size_t(r) * nb + b) * 76;
                std::memcpy(blk, &row_scale, 4);
                for (int j = 4; j < 76; ++j) blk[j] = char(byte_dist(rng));
            }
        }
        return raw;
    }
    if (type == 1020) {
        return make_raw_matrix(tqllm::GGML_Q8_0, rows, cols, rng);
    }
    if (tqllm::gguf_is_fitq2_dense(type)) {
        const uint8_t code = fitq2_type_to_code(type);
        const bool plain8 = (code == tqllm::kFitqCodePlain8);
        tqllm::FitqMat hdr{};
        hdr.code = code;
        hdr.rows = uint32_t(rows);
        hdr.cols = uint32_t(cols);
        hdr.rot_in_log2 = 7;
        hdr.rot_out_log2 = (rows % 128 == 0) ? 7 : 0;
        hdr.flags = uint8_t((plain8 ? tqllm::kFitqV2Plain8Flags : tqllm::kFitqV2Flags) | tqllm::kFitqFlagInSign |
                            (hdr.rot_out_log2 ? tqllm::kFitqFlagOutSign : 0u));
        hdr.sign_bytes = uint32_t(cols / 8);
        hdr.row_scale_bytes = uint32_t(rows) * 4u;
        hdr.out_sign_bytes = hdr.rot_out_log2 ? uint32_t(rows / 8) : 0u;
        hdr.unit = plain8 ? 1.0f : (code == tqllm::kFitqCodeFq3p5 ? 0.14546478f : (code == tqllm::kFitqCodeFq5 ? 0.03301749f : 0.125f));
        hdr.centre = tqllm::fitq_code_centre(code);
        hdr.stream_bytes = uint32_t(size_t(rows / 16) * size_t(cols / 16) * tqllm::fitq_tile_bytes(code));
        hdr.slot_bytes = 0;
        const size_t total = size_t(tqllm::fitq_stream_offset(hdr, false) + hdr.stream_bytes);
        std::vector<char> raw(total, 0);
        std::memcpy(raw.data(), &hdr, sizeof hdr);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        for (size_t i = sizeof hdr; i < total; ++i) raw[i] = char(byte_dist(rng));
        std::uniform_real_distribution<float> sc(plain8 ? 0.002f : 0.05f, plain8 ? 0.015f : 0.35f);
        const size_t scale_off = sizeof hdr + hdr.sign_bytes;
        for (int r = 0; r < rows; ++r) {
            const float v = sc(rng);
            std::memcpy(raw.data() + scale_off + size_t(r) * 4u, &v, 4u);
        }
        return raw;
    }
    if (type >= tqllm::GGML_FITQ_T2 && type <= tqllm::GGML_FITQ_PLAIN8) {
        const uint8_t code = uint8_t(type - tqllm::GGML_FITQ_T2);
        const bool plain8 = code == tqllm::kFitqCodePlain8;
        tqllm::FitqMat hdr{};
        hdr.code = code;
        hdr.rot_in_log2 = (cols % 512 == 0) ? 9 : 7;
        hdr.rot_out_log2 = (rows % 128 == 0) ? 7 : 0;
        hdr.flags = uint8_t(2 * (hdr.rot_in_log2 != 0) + (hdr.rot_out_log2 != 0));
        hdr.rows = uint32_t(rows);
        hdr.cols = uint32_t(cols);
        hdr.sign_bytes = hdr.rot_in_log2 ? uint32_t((cols + 31) / 32 * 4) : 0;
        hdr.row_scale_bytes = uint32_t(rows * 2);
        hdr.out_sign_bytes = hdr.rot_out_log2 ? uint32_t((rows + 31) / 32 * 4) : 0;
        hdr.stream_bytes = uint32_t(tqllm::gguf_tensor_bytes(type, {uint64_t(cols), uint64_t(rows)}, "w"));
        hdr.slot_bytes = 0;
        hdr.unit = plain8 ? 1.f : 0.125f;
        hdr.centre = tqllm::fitq_code_centre(code);
        const size_t total = size_t(tqllm::fitq_stream_offset(hdr, false) + hdr.stream_bytes);
        std::vector<char> raw(total);
        std::memcpy(raw.data(), &hdr, sizeof hdr);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        for (size_t i = sizeof hdr; i < total; ++i) raw[i] = char(byte_dist(rng));
        std::uniform_real_distribution<float> sc(0.002f, 0.015f);
        const size_t scale_off = sizeof hdr + hdr.sign_bytes;
        for (int r = 0; r < rows; ++r) {
            const __half h = __float2half_rn(sc(rng));
            std::memcpy(raw.data() + scale_off + size_t(r) * 2, &h, 2);
        }
        return raw;
    }
    const uint64_t bytes = tqllm::gguf_tensor_bytes(type, {uint64_t(cols), uint64_t(rows)}, "w");
    std::vector<char> raw(static_cast<size_t>(bytes));
    std::uniform_int_distribution<int> byte_dist(0, 0x3B);
    for (auto & c : raw) c = char(byte_dist(rng));
    uint64_t bw = 0, bpb = 0;
    if (tqllm::gguf_block_layout(type, bw, bpb) && bw > 0 && bpb > 0) {
        const size_t nblk = raw.size() / size_t(bpb);
        std::uniform_real_distribution<float> sc(0.002f, 0.015f);
        auto put_f16 = [](char * p, int off, float v) {
            const __half h = __float2half_rn(v);
            std::memcpy(p + off, &h, 2);
        };
        for (size_t b = 0; b < nblk; ++b) {
            char * p = raw.data() + b * size_t(bpb);
            if (type == tqllm::GGML_Q6_K) {
                put_f16(p, 208, sc(rng) / 8.f);
                for (int j = 192; j < 208; ++j) p[j] = char(1 + (static_cast<unsigned char>(p[j]) % 16));
            } else if (type == tqllm::GGML_Q2_K) {
                put_f16(p, 80, sc(rng) / 4.f);
                put_f16(p, 82, sc(rng) / 4.f);
            } else if (type == tqllm::GGML_Q3_K) {
                put_f16(p, 108, sc(rng) / 4.f);
            } else if (type == tqllm::GGML_Q4_K || type == tqllm::GGML_Q5_K ||
                       type == tqllm::GGML_Q4_1 || type == tqllm::GGML_Q5_1 ||
                       type == tqllm::GGML_FQ4) {
                put_f16(p, 0, sc(rng) / 4.f);
                put_f16(p, 2, sc(rng) / 4.f);
            } else if (type == tqllm::GGML_MXFP4) {
                p[0] = char(0x76 + int(b % 9));  // finite E8M0 scale
            } else if (type == tqllm::GGML_Q8_0 || type == tqllm::GGML_IQ4_NL || type == tqllm::GGML_IQ4_XS ||
                       type == tqllm::GGML_IQ3_XXS || type == tqllm::GGML_IQ3_S || type == tqllm::GGML_IQ2_S ||
                       type == tqllm::GGML_IQ2_XS || type == tqllm::GGML_IQ2_XXS || type == tqllm::GGML_IQ1_S ||
                       type == tqllm::GGML_TQV12 || type == tqllm::GGML_TQT ||
                       type == tqllm::GGML_FNT5 || type == tqllm::GGML_FNT5X ||
                       type == tqllm::GGML_FNT4G512 || type == tqllm::GGML_FNT5G512 ||
                       type == tqllm::GGML_FNT6G512 || type == tqllm::GGML_FNT7G512) {
                put_f16(p, 0, sc(rng) / 4.f);
            } else if (type == tqllm::GGML_IQ1_M) {
                const __half dh = __float2half_rn(sc(rng) / 4.f);
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, &dh, 2);
                for (int k = 0; k < 4; ++k) {
                    uint16_t sv = 0;
                    std::memcpy(&sv, p + 48 + k * 2, 2);
                    sv = uint16_t((sv & 0x0FFFu) | (((d_bits >> (k * 4)) & 0xFu) << 12));
                    std::memcpy(p + 48 + k * 2, &sv, 2);
                }
            }
        }
    }
    return raw;
}

struct LoadedMatrix {
    std::vector<void *> keep;
    std::unique_ptr<tqllm::WeightFormat> owned_fmt;
    tqllm::Mat mat;
    ~LoadedMatrix() {
        for (void * p : keep) cudaFree(p);
    }
};

static bool load_single_format(uint32_t type, int rows, int cols, std::mt19937 & rng, LoadedMatrix & out, std::string & err) {
    const auto * wf = tqllm::weight_format(type);
    if (!wf) {
        err = "not registered";
        return false;
    }
    try {
        const auto raw = make_raw_matrix(type, rows, cols, rng);
        tqllm::Upload up = [&](const void * h, size_t n) -> const void * {
            void * p = nullptr;
            check_cuda(cudaMalloc(&p, n), "cudaMalloc weight");
            check_cuda(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice), "cudaMemcpy weight");
            out.keep.push_back(p);
            return p;
        };
        out.mat = wf->load(raw, rows, cols, up, nullptr);
        return true;
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
}

static bool load_ud_composite(uint32_t type_a, uint32_t type_b, int rows, int cols, std::mt19937 & rng,
                              LoadedMatrix & out, std::string & err) {
    const auto * fa = tqllm::weight_format(type_a);
    const auto * fb = tqllm::weight_format(type_b);
    if (!fa || !fb) {
        err = "component format not registered";
        return false;
    }
    try {
        const int r_a = rows / 2;
        const int r_b = rows - r_a;
        const auto raw_a = make_raw_matrix(type_a, r_a, cols, rng);
        const auto raw_b = make_raw_matrix(type_b, r_b, cols, rng);
        tqllm::Upload up = [&](const void * h, size_t n) -> const void * {
            void * p = nullptr;
            check_cuda(cudaMalloc(&p, n), "cudaMalloc composite");
            check_cuda(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice), "cudaMemcpy composite");
            out.keep.push_back(p);
            return p;
        };
        std::vector<tqllm::Mat> parts;
        parts.push_back(fa->load(raw_a, r_a, cols, up, nullptr));
        parts.push_back(fb->load(raw_b, r_b, cols, up, nullptr));
        out.owned_fmt = tqllm::composite_format(std::move(parts));
        if (!out.owned_fmt) {
            err = "composite_format returned null";
            return false;
        }
        out.mat = tqllm::Mat{nullptr, 1100, rows, cols, nullptr, out.owned_fmt.get()};
        return true;
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
}

struct AuditRow {
    std::string label;
    uint32_t type = 0;
    int max_exact = 0;
    size_t hist_n1_diff = 0;
    size_t hist_n4_diff = 0;
    size_t repeat100_diff = 0;
    size_t width_diff[4] = {0, 0, 0, 0};
    int width_ulp[4] = {0, 0, 0, 0};
    bool width_skip[4] = {false, false, false, false};
    bool skipped = false;
    std::string note;
};

static std::vector<uint16_t> run_matvec_bits(const tqllm::Mat & m, const __half * dx, __nv_bfloat16 * dy, int n) {
    check_cuda(cudaMemset(dy, 0, size_t(n) * m.rows * sizeof(uint16_t)), "memset dy");
    m.fmt->matvec(m, dx, dy, n, nullptr);
    check_cuda(cudaDeviceSynchronize(), "matvec sync");
    std::vector<uint16_t> out(size_t(n) * m.rows);
    check_cuda(cudaMemcpy(out.data(), dy, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "memcpy dy");
    return out;
}

static size_t count_diff_bits(const std::vector<uint16_t> & a, const std::vector<uint16_t> & b, int * max_ulp_out = nullptr) {
    size_t diffs = 0;
    int worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            ++diffs;
            worst = std::max(worst, bf16_ulp(a[i], b[i]));
        }
    }
    if (max_ulp_out) *max_ulp_out = worst;
    return diffs;
}

static AuditRow audit_matrix(const std::string & label, uint32_t type, LoadedMatrix & lm,
                               const __half * dx_det, const std::vector<__half *> & dx_rand,
                               __nv_bfloat16 * dy, std::mt19937 & rng) {
    AuditRow row;
    row.label = label;
    row.type = type;
    row.max_exact = lm.mat.fmt->max_exact_cols();

    // Probe single call first to detect formats unsupported on this GPU arch (e.g., Volta vs Ampere+).
    try {
        (void) run_matvec_bits(lm.mat, dx_det, dy, 1);
    } catch (const std::exception & e) {
        cudaGetLastError();
        row.skipped = true;
        row.note = e.what();
        return row;
    }

    // 1. History / cache-state invariance: n=1 and n=4 before and after 32 random interfering calls.
    const auto base_n1 = run_matvec_bits(lm.mat, dx_det, dy, 1);
    const auto base_n4 = run_matvec_bits(lm.mat, dx_det, dy, 4);
    const int ni_cap = std::max(1, std::min(kMaxN, lm.mat.fmt->max_batch_cols()));
    std::uniform_int_distribution<int> n_dist(1, ni_cap);
    std::uniform_int_distribution<size_t> x_dist(0, dx_rand.size() - 1);
    for (int step = 0; step < 32; ++step) {
        const int ni = n_dist(rng);
        const __half * xi = dx_rand[x_dist(rng)];
        lm.mat.fmt->matvec(lm.mat, xi, dy, ni, nullptr);
    }
    check_cuda(cudaDeviceSynchronize(), "interference sync");
    const auto post_n1 = run_matvec_bits(lm.mat, dx_det, dy, 1);
    const auto post_n4 = run_matvec_bits(lm.mat, dx_det, dy, 4);
    row.hist_n1_diff = count_diff_bits(base_n1, post_n1);
    row.hist_n4_diff = count_diff_bits(base_n4, post_n4);

    // 2. n=1 repeatability across 100 iterations (race sanity).
    for (int it = 0; it < 100; ++it) {
        const auto cur = run_matvec_bits(lm.mat, dx_det, dy, 1);
        row.repeat100_diff += count_diff_bits(base_n1, cur);
    }

    // 3. Verify-width invariance audit: n=1 per column k vs batch n={2, 4, 8, 16}.
    std::vector<uint16_t> single_cols(size_t(kMaxN) * kRows);
    for (int k = 0; k < kMaxN; ++k) {
        const auto col_k = run_matvec_bits(lm.mat, dx_det + size_t(k) * kCols, dy, 1);
        std::memcpy(single_cols.data() + size_t(k) * kRows, col_k.data(), size_t(kRows) * sizeof(uint16_t));
    }
    const int widths[4] = {2, 4, 8, 16};
    for (int wi = 0; wi < 4; ++wi) {
        const int nw = widths[wi];
        try {
            const auto batched = run_matvec_bits(lm.mat, dx_det, dy, nw);
            std::vector<uint16_t> expected(batched.size());
            std::memcpy(expected.data(), single_cols.data(), expected.size() * sizeof(uint16_t));
            row.width_diff[wi] = count_diff_bits(expected, batched, &row.width_ulp[wi]);
        } catch (const std::exception &) {
            cudaGetLastError();
            row.width_skip[wi] = true;
            if (row.max_exact >= nw) {
                row.width_diff[wi] = 1;
                row.width_ulp[wi] = -1;
            }
        }
    }
    return row;
}

static std::vector<uint16_t> run_matvec_a8_bits(const tqllm::Mat & m, const float * dx, __nv_bfloat16 * dy, int n) {
    check_cuda(cudaMemset(dy, 0, size_t(n) * m.rows * sizeof(uint16_t)), "memset dy");
    m.fmt->project_a8(m, dx, dy, tqllm::A8OutMode::BF16, n, nullptr);
    check_cuda(cudaDeviceSynchronize(), "matvec_a8 sync");
    std::vector<uint16_t> out(size_t(n) * m.rows);
    check_cuda(cudaMemcpy(out.data(), dy, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "memcpy dy");
    return out;
}

static AuditRow audit_matrix_a8(const std::string & label, uint32_t type, LoadedMatrix & lm,
                                const float * dx_det, const std::vector<float *> & dx_rand,
                                __nv_bfloat16 * dy, std::mt19937 & rng) {
    AuditRow row;
    row.label = label;
    row.type = type;
    row.max_exact = lm.mat.fmt->max_exact_cols();

    const auto base_n1 = run_matvec_a8_bits(lm.mat, dx_det, dy, 1);
    const auto base_n4 = run_matvec_a8_bits(lm.mat, dx_det, dy, 4);
    const int ni_cap = std::max(1, std::min(kMaxN, lm.mat.fmt->max_batch_cols()));
    std::uniform_int_distribution<int> n_dist(1, ni_cap);
    std::uniform_int_distribution<size_t> x_dist(0, dx_rand.size() - 1);
    for (int step = 0; step < 32; ++step) {
        const int ni = n_dist(rng);
        const float * xi = dx_rand[x_dist(rng)];
        lm.mat.fmt->project_a8(lm.mat, xi, dy, tqllm::A8OutMode::BF16, ni, nullptr);
    }
    check_cuda(cudaDeviceSynchronize(), "interference sync a8");
    const auto post_n1 = run_matvec_a8_bits(lm.mat, dx_det, dy, 1);
    const auto post_n4 = run_matvec_a8_bits(lm.mat, dx_det, dy, 4);
    row.hist_n1_diff = count_diff_bits(base_n1, post_n1);
    row.hist_n4_diff = count_diff_bits(base_n4, post_n4);

    for (int it = 0; it < 100; ++it) {
        const auto cur = run_matvec_a8_bits(lm.mat, dx_det, dy, 1);
        row.repeat100_diff += count_diff_bits(base_n1, cur);
    }

    std::vector<uint16_t> single_cols(size_t(kMaxN) * kRows);
    for (int k = 0; k < kMaxN; ++k) {
        const auto col_k = run_matvec_a8_bits(lm.mat, dx_det + size_t(k) * kCols, dy, 1);
        std::memcpy(single_cols.data() + size_t(k) * kRows, col_k.data(), size_t(kRows) * sizeof(uint16_t));
    }
    const int widths[4] = {2, 4, 8, 16};
    for (int wi = 0; wi < 4; ++wi) {
        const int nw = widths[wi];
        try {
            const auto batched = run_matvec_a8_bits(lm.mat, dx_det, dy, nw);
            std::vector<uint16_t> expected(batched.size());
            std::memcpy(expected.data(), single_cols.data(), expected.size() * sizeof(uint16_t));
            row.width_diff[wi] = count_diff_bits(expected, batched, &row.width_ulp[wi]);
        } catch (const std::exception &) {
            cudaGetLastError();
            row.width_skip[wi] = true;
            if (row.max_exact >= nw) {
                row.width_diff[wi] = 1;
                row.width_ulp[wi] = -1;
            }
        }
    }
    return row;
}

struct ExpertAuditRow {
    std::string label;
    uint32_t type = 0;
    int u4h = -1;
    size_t mv_solo_diff = 0;
    int mv_solo_ulp = 0;
    size_t dedup_solo_diff = 0;
    int dedup_solo_ulp = 0;
    size_t gemm_hist_diff = 0;
    size_t gemm_solo_diff = 0;
    int gemm_solo_ulp = 0;
    size_t mmq_hist_diff = 0;
    size_t mmq_solo_diff = 0;
    int mmq_solo_ulp = 0;
    double mmq_rel_rms = -1.0;
    bool mmq_req_fail = false;
    std::string mmq_note;
    bool skipped = false;
    std::string note;
};

static bool load_expert_bank(uint32_t type, int experts, int rows, int cols, std::mt19937 & rng,
                             LoadedMatrix & out, std::vector<char> & raw_out, std::string & err) {
    const auto * wf = tqllm::expert_weight_format(type);
    if (!wf) {
        err = "expert format not registered";
        return false;
    }
    try {
        if (type == tqllm::GGML_FITQ_EXPS) {
            constexpr uint8_t kCodes[] = {0, 1, 2, 3, 4, 5, 6, 7};
            const uint32_t rot_in_log2 = (cols % 512 == 0) ? 9 : 7;
            const uint32_t rot_out_log2 = (rows % 128 == 0) ? 7 : 0;
            const uint32_t sign_bytes = uint32_t((cols + 31) / 32 * 4);
            const uint32_t scale_bytes = uint32_t(rows * 2);
            const uint32_t out_sign_bytes = rot_out_log2 ? uint32_t((rows + 31) / 32 * 4) : 0;
            const uint32_t max_stream = uint32_t(size_t(rows) * size_t(cols));  // plain8 is widest
            const size_t prefix = sizeof(tqllm::FitqMat) + sign_bytes + scale_bytes + out_sign_bytes;
            const size_t aligned_prefix = (prefix + 15u) & ~size_t(15);
            const uint32_t slot_bytes = uint32_t((aligned_prefix + max_stream + 63u) & ~size_t(63));
            char * bank = nullptr;
            check_cuda(cudaMalloc(&bank, size_t(experts) * slot_bytes), "cudaMalloc FITQ expert bank");
            out.keep.push_back(bank);
            raw_out.resize(size_t(experts) * slot_bytes);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_real_distribution<float> sc(0.002f, 0.015f);
            for (int e = 0; e < experts; ++e) {
                const uint8_t code = kCodes[e % 8];
                const bool plain8 = code == tqllm::kFitqCodePlain8;
                tqllm::FitqMat hdr{};
                hdr.code = code;
                hdr.rot_in_log2 = uint8_t(rot_in_log2);
                hdr.rot_out_log2 = uint8_t(rot_out_log2);
                hdr.flags = uint8_t(2 + (rot_out_log2 != 0));
                hdr.rows = uint32_t(rows);
                hdr.cols = uint32_t(cols);
                hdr.sign_bytes = sign_bytes;
                hdr.row_scale_bytes = scale_bytes;
                hdr.out_sign_bytes = out_sign_bytes;
                hdr.stream_bytes = uint32_t(tqllm::gguf_tensor_bytes(tqllm::GGML_FITQ_T2 + code, {uint64_t(cols), uint64_t(rows)}, "w"));
                hdr.slot_bytes = slot_bytes;
                hdr.unit = plain8 ? 1.f : 0.125f;
                hdr.centre = tqllm::fitq_code_centre(code);
                std::vector<char> slot(slot_bytes, 0);
                std::memcpy(slot.data(), &hdr, sizeof hdr);
                const size_t fill_end = size_t(tqllm::fitq_stream_offset(hdr, false) + hdr.stream_bytes);
                for (size_t i = sizeof hdr; i < fill_end; ++i) slot[i] = char(byte_dist(rng));
                for (int r = 0; r < rows; ++r) {
                    const __half h = __float2half_rn(sc(rng));
                    std::memcpy(slot.data() + sizeof hdr + sign_bytes + size_t(r) * 2, &h, 2);
                }
                std::memcpy(raw_out.data() + size_t(e) * slot_bytes, slot.data(), slot_bytes);
                tqllm::Upload up = [&](const void * h, size_t n) -> const void * {
                    if (n != slot_bytes) throw std::runtime_error("FITQ expert slot size mismatch");
                    char * dst = bank + size_t(e) * slot_bytes;
                    check_cuda(cudaMemcpy(dst, h, n, cudaMemcpyHostToDevice), "memcpy FITQ expert slot");
                    return dst;
                };
                (void) wf->load(slot, rows, cols, up, nullptr);
            }
            out.mat = {bank, type, experts * rows, cols, nullptr, wf, nullptr, slot_bytes};
            return true;
        }
        raw_out = make_raw_matrix(type, experts * rows, cols, rng);
        tqllm::Upload up = [&](const void * h, size_t n) -> const void * {
            void * p = nullptr;
            check_cuda(cudaMalloc(&p, n), "cudaMalloc expert weight");
            check_cuda(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice), "cudaMemcpy expert weight");
            out.keep.push_back(p);
            return p;
        };
        out.mat = wf->load(raw_out, experts * rows, cols, up, nullptr);
        return true;
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
}

static size_t compare_expert_slices(const std::vector<uint16_t> & solo, const std::vector<uint16_t> & mix,
                                    const std::vector<int> & assign_list, int rows, int & max_ulp) {
    size_t diffs = 0;
    for (int a : assign_list) {
        const size_t base = size_t(a) * size_t(rows);
        for (int r = 0; r < rows; ++r) {
            const uint16_t u = solo[base + size_t(r)];
            const uint16_t v = mix[base + size_t(r)];
            if (u != v) {
                ++diffs;
                max_ulp = std::max(max_ulp, bf16_ulp(u, v));
            }
        }
    }
    return diffs;
}

static std::vector<uint16_t> download_bf16(const __nv_bfloat16 * d, size_t count) {
    std::vector<uint16_t> out(count);
    check_cuda(cudaMemcpy(out.data(), d, count * sizeof(uint16_t), cudaMemcpyDeviceToHost), "memcpy bf16");
    return out;
}

static ExpertAuditRow audit_expert_format(const std::string & label, uint32_t type, int cols, std::mt19937 & rng) {
    ExpertAuditRow row;
    row.label = label;
    row.type = type;

    const std::vector<std::vector<int>> dists = {
        {300, 150, 75, 70, 40, 36, 20, 9},
        {1, 4, 8, 16, 32, 65},
    };
    constexpr int kRowsFast = 128;
    constexpr int kRowsFallback = 96;
    constexpr int kMaxE = 8;
    constexpr int kMaxA = 700;

    LoadedMatrix lm128, lm96;
    std::vector<char> raw128, raw96;
    std::string err;
    if (!load_expert_bank(type, kMaxE, kRowsFast, cols, rng, lm128, raw128, err)) {
        row.skipped = true;
        row.note = err;
        return row;
    }
    const auto * rf = lm128.mat.fmt;
    row.u4h = rf->gemm_f32_id() >= 0 ? rf->gemm_f32_id() : rf->u4h_id();

    std::normal_distribution<float> nd(0.f, 0.25f);
    std::vector<__half> hx(size_t(kMaxA) * cols);
    for (auto & v : hx) v = __float2half_rn(nd(rng));
    __half * dx = nullptr;
    __nv_bfloat16 * dy_mix = nullptr, * dy_solo = nullptr;
    int * d_ids = nullptr, * d_counts = nullptr, * d_groups = nullptr, * d_dmap = nullptr;
    int2 * d_tiles = nullptr;
    void * d_yq = nullptr;
    check_cuda(cudaMalloc(&dx, hx.size() * sizeof(__half)), "cudaMalloc exp dx");
    check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__half), cudaMemcpyHostToDevice), "memcpy exp dx");
    check_cuda(cudaMalloc(&dy_mix, size_t(kMaxA) * kRowsFast * sizeof(__nv_bfloat16)), "cudaMalloc dy_mix");
    check_cuda(cudaMalloc(&dy_solo, size_t(kMaxA) * kRowsFast * sizeof(__nv_bfloat16)), "cudaMalloc dy_solo");
    check_cuda(cudaMalloc(&d_ids, size_t(kMaxA) * sizeof(int)), "cudaMalloc d_ids");
    check_cuda(cudaMalloc(&d_counts, size_t(kMaxE) * sizeof(int)), "cudaMalloc d_counts");
    check_cuda(cudaMalloc(&d_groups, size_t(kMaxE) * kMaxA * sizeof(int)), "cudaMalloc d_groups");
    check_cuda(cudaMalloc(&d_dmap, size_t(2) * kMaxA * tqllm_cuda::kDedupStride * sizeof(int)), "cudaMalloc d_dmap");
    check_cuda(cudaMalloc(&d_tiles, size_t(tqllm_cuda::mmq_max_tiles(kMaxA, kMaxE) + 64) * sizeof(int2)), "cudaMalloc d_tiles");
    check_cuda(cudaMalloc(&d_yq, tqllm_cuda::mmq_act_bytes(kMaxA, cols)), "cudaMalloc d_yq");

    auto cleanup = [&] {
        cudaFree(dx);
        cudaFree(dy_mix);
        cudaFree(dy_solo);
        cudaFree(d_ids);
        cudaFree(d_counts);
        cudaFree(d_groups);
        cudaFree(d_dmap);
        cudaFree(d_tiles);
        cudaFree(d_yq);
    };

    try {
        for (size_t di = 0; di < dists.size(); ++di) {
            const auto & counts = dists[di];
            const int E = int(counts.size());
            int A = 0, cap = 0;
            for (int c : counts) {
                A += c;
                cap = std::max(cap, c);
            }
            std::vector<int> ids_mix(static_cast<size_t>(A));
            std::vector<std::vector<int>> by_exp(static_cast<size_t>(E));
            {
                std::vector<int> rem = counts;
                int a = 0;
                while (a < A) {
                    for (int z = 0; z < E && a < A; ++z) {
                        if (rem[size_t(z)] > 0) {
                            ids_mix[size_t(a)] = z;
                            by_exp[size_t(z)].push_back(a);
                            --rem[size_t(z)];
                            ++a;
                        }
                    }
                }
            }
            std::vector<int> groups_mix(size_t(E) * cap, 0);
            for (int z = 0; z < E; ++z) {
                for (size_t j = 0; j < by_exp[size_t(z)].size(); ++j)
                    groups_mix[size_t(z) * cap + j] = by_exp[size_t(z)][j];
            }
            check_cuda(cudaMemcpy(d_ids, ids_mix.data(), size_t(A) * sizeof(int), cudaMemcpyHostToDevice), "memcpy d_ids");
            check_cuda(cudaMemcpy(d_counts, counts.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "memcpy d_counts");
            check_cuda(cudaMemcpy(d_groups, groups_mix.data(), groups_mix.size() * sizeof(int), cudaMemcpyHostToDevice), "memcpy d_groups");

            // a. rf->expert_matvec & rf->expert_matvec_dedup2 (solo vs mixed) on D2 (A=126)
            if (di == 1) {
                if (rf->has_expert_matvec()) {
                    check_cuda(cudaMemset(dy_mix, 0, size_t(A) * kRowsFast * sizeof(uint16_t)), "memset dy_mix");
                    rf->expert_matvec(lm128.mat, dx, dy_mix, kRowsFast, d_ids, A, 1, true, nullptr);
                    check_cuda(cudaDeviceSynchronize(), "exp mv mix");
                    const auto mv_mix = download_bf16(dy_mix, size_t(A) * kRowsFast);

                    __half * dx_solo = nullptr;
                    check_cuda(cudaMalloc(&dx_solo, size_t(cap) * cols * sizeof(__half)), "cudaMalloc dx_solo");
                    for (int z = 0; z < E; ++z) {
                        const int cz = counts[size_t(z)];
                        std::vector<__half> hx_solo(size_t(cz) * cols);
                        std::vector<int> ids_solo(size_t(cz), z);
                        for (int j = 0; j < cz; ++j) {
                            const int a = by_exp[size_t(z)][size_t(j)];
                            std::memcpy(hx_solo.data() + size_t(j) * cols, hx.data() + size_t(a) * cols, size_t(cols) * sizeof(__half));
                        }
                        check_cuda(cudaMemcpy(dx_solo, hx_solo.data(), hx_solo.size() * sizeof(__half), cudaMemcpyHostToDevice), "memcpy dx_solo");
                        check_cuda(cudaMemcpy(d_ids, ids_solo.data(), size_t(cz) * sizeof(int), cudaMemcpyHostToDevice), "memcpy ids_solo");
                        check_cuda(cudaMemset(dy_solo, 0, size_t(cz) * kRowsFast * sizeof(uint16_t)), "memset dy_solo");
                        rf->expert_matvec(lm128.mat, dx_solo, dy_solo, kRowsFast, d_ids, cz, 1, true, nullptr);
                        check_cuda(cudaDeviceSynchronize(), "exp mv solo");
                        const auto mv_solo = download_bf16(dy_solo, size_t(cz) * kRowsFast);
                        for (int j = 0; j < cz; ++j) {
                            const int a = by_exp[size_t(z)][size_t(j)];
                            for (int r = 0; r < kRowsFast; ++r) {
                                const uint16_t u = mv_solo[size_t(j) * kRowsFast + size_t(r)];
                                const uint16_t v = mv_mix[size_t(a) * kRowsFast + size_t(r)];
                                if (u != v) {
                                    ++row.mv_solo_diff;
                                    row.mv_solo_ulp = std::max(row.mv_solo_ulp, bf16_ulp(u, v));
                                }
                            }
                        }
                    }
                    cudaFree(dx_solo);
                    check_cuda(cudaMemcpy(d_ids, ids_mix.data(), size_t(A) * sizeof(int), cudaMemcpyHostToDevice), "restore d_ids");
                }
                if (rf->has_expert_dedup()) {
                    auto build_dmap = [&](int only_z) -> int {
                        std::vector<int> dm;
                        int ng = 0;
                        for (int z = 0; z < E; ++z) {
                            if (only_z >= 0 && z != only_z) continue;
                            const auto & as = by_exp[size_t(z)];
                            for (size_t c0 = 0; c0 < as.size(); c0 += tqllm_cuda::kDedupCols) {
                                std::vector<int> grp(tqllm_cuda::kDedupStride, 0);
                                const int nc = int(std::min<size_t>(tqllm_cuda::kDedupCols, as.size() - c0));
                                grp[0] = z;
                                grp[1] = nc;
                                for (int c = 0; c < nc; ++c) {
                                    grp[2 + c] = as[c0 + size_t(c)];
                                    grp[2 + tqllm_cuda::kDedupCols + c] = as[c0 + size_t(c)];
                                }
                                dm.insert(dm.end(), grp.begin(), grp.end());
                                ++ng;
                            }
                        }
                        check_cuda(cudaMemcpy(d_dmap, dm.data(), dm.size() * sizeof(int), cudaMemcpyHostToDevice), "memcpy d_dmap");
                        return ng;
                    };
                    const int ng_mix = build_dmap(-1);
                    check_cuda(cudaMemset(dy_mix, 0, size_t(A) * kRowsFast * sizeof(uint16_t)), "memset dedup mix");
                    rf->expert_matvec_dedup2(lm128.mat, lm128.mat, dx, dy_mix, dy_solo, kRowsFast, d_dmap, ng_mix, nullptr);
                    check_cuda(cudaDeviceSynchronize(), "dedup2 mix");
                    const auto dd_mix = download_bf16(dy_mix, size_t(A) * kRowsFast);
                    for (int z = 0; z < E; ++z) {
                        const int ng_solo = build_dmap(z);
                        check_cuda(cudaMemset(dy_mix, 0, size_t(A) * kRowsFast * sizeof(uint16_t)), "memset dedup solo");
                        rf->expert_matvec_dedup2(lm128.mat, lm128.mat, dx, dy_mix, dy_solo, kRowsFast, d_dmap, ng_solo, nullptr);
                        check_cuda(cudaDeviceSynchronize(), "dedup2 solo");
                        const auto dd_solo = download_bf16(dy_mix, size_t(A) * kRowsFast);
                        row.dedup_solo_diff += compare_expert_slices(dd_solo, dd_mix, by_exp[size_t(z)], kRowsFast, row.dedup_solo_ulp);
                    }
                }
            }

            // b. rf->expert_gemm (history + solo vs mixed)
            check_cuda(cudaMemset(dy_mix, 0, size_t(A) * kRowsFast * sizeof(uint16_t)), "memset gemm mix");
            if (rf->expert_gemm(lm128.mat, dx, dy_mix, kRowsFast, d_counts, d_groups, cap, E, 1, true, nullptr)) {
                check_cuda(cudaDeviceSynchronize(), "gemm mix");
                const auto gemm_base = download_bf16(dy_mix, size_t(A) * kRowsFast);
                for (int it = 0; it < 6; ++it) {
                    std::vector<int> ic = counts;
                    std::rotate(ic.begin(), ic.begin() + (it % E), ic.end());
                    check_cuda(cudaMemcpy(d_counts, ic.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "memcpy ic");
                    rf->expert_gemm(lm128.mat, dx, dy_solo, kRowsFast, d_counts, d_groups, cap, E, 1, true, nullptr);
                }
                check_cuda(cudaMemcpy(d_counts, counts.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "restore counts");
                check_cuda(cudaMemset(dy_mix, 0, size_t(A) * kRowsFast * sizeof(uint16_t)), "memset gemm post");
                rf->expert_gemm(lm128.mat, dx, dy_mix, kRowsFast, d_counts, d_groups, cap, E, 1, true, nullptr);
                check_cuda(cudaDeviceSynchronize(), "gemm post");
                const auto gemm_post = download_bf16(dy_mix, size_t(A) * kRowsFast);
                row.gemm_hist_diff += count_diff_bits(gemm_base, gemm_post);

                for (int z = 0; z < E; ++z) {
                    std::vector<int> c_solo(size_t(E), 0);
                    c_solo[size_t(z)] = counts[size_t(z)];
                    check_cuda(cudaMemcpy(d_counts, c_solo.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "memcpy c_solo");
                    check_cuda(cudaMemset(dy_solo, 0, size_t(A) * kRowsFast * sizeof(uint16_t)), "memset gemm solo");
                    rf->expert_gemm(lm128.mat, dx, dy_solo, kRowsFast, d_counts, d_groups, cap, E, 1, true, nullptr);
                    check_cuda(cudaDeviceSynchronize(), "gemm solo");
                    const auto g_solo = download_bf16(dy_solo, size_t(A) * kRowsFast);
                    row.gemm_solo_diff += compare_expert_slices(g_solo, gemm_base, by_exp[size_t(z)], kRowsFast, row.gemm_solo_ulp);
                }
                check_cuda(cudaMemcpy(d_counts, counts.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "restore counts");
            }

            // c. tqllm_cuda::mmq_expert_gemm (fallback=false rows=128, fallback=true rows=96, tiled=false/true)
            const bool need_mmq = (row.u4h == 18 || row.u4h == 7 || row.u4h == 2 || row.u4h == 9 || row.u4h == 12);
            if (need_mmq && !tqllm_cuda::mmq_supports(row.u4h, cols)) {
                row.mmq_req_fail = true;
                if (row.mmq_note.empty()) row.mmq_note = "mmq_supports=false";
            }
            if (row.u4h >= 0 && tqllm_cuda::mmq_supports(row.u4h, cols)) {
                const int layout = tqllm_cuda::mmq_act_layout(row.u4h);
                tqllm_cuda::mmq_quantize_act(dx, A, cols, d_yq, nullptr, layout);
                const int tiles_cap = tqllm_cuda::mmq_max_tiles(cap, E);

                auto check_fp64_ref = [&](const std::vector<char> & raw_bank, const std::vector<uint16_t> & got_bf16,
                                          int nrows, const char * tag) {
                    if (!need_mmq) return;
                    std::vector<float> w_ref(size_t(kMaxE) * nrows * cols);
                    tqllm::dequantize_host(type, raw_bank.data(), w_ref.data(), int64_t(kMaxE) * nrows * cols);
                    double num = 0.0, den = 0.0;
                    for (int a = 0; a < A; ++a) {
                        const int e = ids_mix[size_t(a)];
                        const __half * xp = hx.data() + size_t(a) * cols;
                        for (int r = 0; r < nrows; ++r) {
                            const float * wp = w_ref.data() + (size_t(e) * nrows + size_t(r)) * cols;
                            double acc = 0.0;
                            for (int c = 0; c < cols; ++c) {
                                acc += double(wp[c]) * double(__half2float(xp[c]));
                            }
                            const uint16_t bits = got_bf16[size_t(a) * nrows + size_t(r)];
                            __nv_bfloat16 bv;
                            std::memcpy(&bv, &bits, 2);
                            const double got = double(__bfloat162float(bv));
                            const double diff = got - acc;
                            num += diff * diff;
                            den += acc * acc;
                        }
                    }
                    const double rel = std::sqrt(num / std::max(den, 1e-30));
                    row.mmq_rel_rms = std::max(row.mmq_rel_rms, rel);
                    // Q2_K (D2S6, layout=2) quantizes activations per 64 values rather than 32, so its Q8_1 RMS is ~6.6e-3.
                    const double rel_limit = (layout == 2) ? 8e-3 : 6e-3;
                    if (!(rel < rel_limit)) {
                        row.mmq_req_fail = true;
                        char buf[96];
                        std::snprintf(buf, sizeof(buf), "%s/D%zu/rel=%.4g", tag, di + 1, rel);
                        if (row.mmq_note.empty()) row.mmq_note = buf;
                    }
                };

                auto run_mmq_variant = [&](const tqllm::Mat & bm, const std::vector<char> & raw_bank,
                                           int nrows, bool tiled_flag, const char * tag) {
                    tqllm_cuda::set_tiled_experts(tiled_flag);
                    check_cuda(cudaMemset(dy_mix, 0, size_t(A) * nrows * sizeof(uint16_t)), "memset mmq mix");
                    const bool ok = tqllm_cuda::mmq_expert_gemm(
                        row.u4h, static_cast<const uint8_t *>(bm.p), bm.aux, tiled_flag, nrows, cols,
                        d_counts, counts.data(), d_groups, cap, E, 1, d_yq, A, dy_mix, d_tiles, tiles_cap, nullptr);
                    check_cuda(cudaDeviceSynchronize(), "mmq mix sync");
                    if (!ok) {
                        if (need_mmq) {
                            row.mmq_req_fail = true;
                            if (row.mmq_note.empty()) row.mmq_note = std::string(tag) + "/mmq=false";
                        }
                        tqllm_cuda::set_tiled_experts(false);
                        return;
                    }
                    const auto mmq_base = download_bf16(dy_mix, size_t(A) * nrows);
                    check_fp64_ref(raw_bank, mmq_base, nrows, tag);

                    for (int it = 0; it < 6; ++it) {
                        std::vector<int> ic = counts;
                        std::rotate(ic.begin(), ic.begin() + (it % E), ic.end());
                        check_cuda(cudaMemcpy(d_counts, ic.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "memcpy mmq ic");
                        tqllm_cuda::mmq_expert_gemm(
                            row.u4h, static_cast<const uint8_t *>(bm.p), bm.aux, tiled_flag, nrows, cols,
                            d_counts, ic.data(), d_groups, cap, E, 1, d_yq, A, dy_solo, d_tiles, tiles_cap, nullptr);
                    }
                    check_cuda(cudaMemcpy(d_counts, counts.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "restore mmq counts");
                    check_cuda(cudaMemset(dy_mix, 0, size_t(A) * nrows * sizeof(uint16_t)), "memset mmq post");
                    tqllm_cuda::mmq_expert_gemm(
                        row.u4h, static_cast<const uint8_t *>(bm.p), bm.aux, tiled_flag, nrows, cols,
                        d_counts, counts.data(), d_groups, cap, E, 1, d_yq, A, dy_mix, d_tiles, tiles_cap, nullptr);
                    check_cuda(cudaDeviceSynchronize(), "mmq post sync");
                    const auto mmq_post = download_bf16(dy_mix, size_t(A) * nrows);
                    row.mmq_hist_diff += count_diff_bits(mmq_base, mmq_post);

                    for (int z = 0; z < E; ++z) {
                        std::vector<int> c_solo(size_t(E), 0);
                        c_solo[size_t(z)] = counts[size_t(z)];
                        check_cuda(cudaMemcpy(d_counts, c_solo.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "memcpy mmq solo");
                        check_cuda(cudaMemset(dy_solo, 0, size_t(A) * nrows * sizeof(uint16_t)), "memset mmq solo");
                        tqllm_cuda::mmq_expert_gemm(
                            row.u4h, static_cast<const uint8_t *>(bm.p), bm.aux, tiled_flag, nrows, cols,
                            d_counts, c_solo.data(), d_groups, cap, E, 1, d_yq, A, dy_solo, d_tiles, tiles_cap, nullptr);
                        check_cuda(cudaDeviceSynchronize(), "mmq solo sync");
                        const auto m_solo = download_bf16(dy_solo, size_t(A) * nrows);
                        int ulp = 0;
                        const size_t d = compare_expert_slices(m_solo, mmq_base, by_exp[size_t(z)], nrows, ulp);
                        if (d) {
                            row.mmq_solo_diff += d;
                            row.mmq_solo_ulp = std::max(row.mmq_solo_ulp, ulp);
                            if (row.mmq_note.empty()) {
                                char buf[96];
                                std::snprintf(buf, sizeof(buf), "%s/D%zu/z=%d(cnt=%d)", tag, di + 1, z, counts[size_t(z)]);
                                row.mmq_note = buf;
                            }
                        }
                    }
                    check_cuda(cudaMemcpy(d_counts, counts.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "restore mmq counts");
                    tqllm_cuda::set_tiled_experts(false);
                };

                run_mmq_variant(lm128.mat, raw128, kRowsFast, false, "r128");
                if (di == 0 || need_mmq) {
                    if (raw96.empty()) (void) load_expert_bank(type, kMaxE, kRowsFallback, cols, rng, lm96, raw96, err);
                    if (!raw96.empty())
                        run_mmq_variant(lm96.mat, raw96, kRowsFallback, false, "r96");
                    const int bpb = tqllm_cuda::tiled_block_bytes(row.u4h);
                    if (bpb > 0 && (cols / 32) % 4 == 0) {
                        LoadedMatrix lm_tiled;
                        std::vector<char> raw_t;
                        if (load_expert_bank(type, kMaxE, kRowsFast, cols, rng, lm_tiled, raw_t, err)) {
                            tqllm_cuda::tile_expert_rows_device(
                                static_cast<char *>(const_cast<void *>(lm_tiled.mat.p)), kMaxE, kRowsFast, cols, bpb, nullptr);
                            check_cuda(cudaDeviceSynchronize(), "tile_expert_rows sync");
                            run_mmq_variant(lm_tiled.mat, raw_t, kRowsFast, true, "r128_tiled");
                        }
                    } else if (need_mmq && row.u4h != 2) {
                        row.mmq_req_fail = true;
                        if (row.mmq_note.empty()) row.mmq_note = "tiled_bpb=0";
                    }
                }
            }
        }
    } catch (const std::exception & e) {
        tqllm_cuda::set_tiled_experts(false);
        cudaGetLastError();
        row.skipped = true;
        row.note = e.what();
    }
    cleanup();
    return row;
}

static void run_bench(std::mt19937 & rng) {
    constexpr int bRows = 4096, bCols = 2048;
    const std::vector<int> d1 = {300, 150, 75, 70, 40, 36, 20, 9};
    const int E = int(d1.size());
    int A = 0, cap = 0;
    for (int c : d1) { A += c; cap = std::max(cap, c); }

    std::normal_distribution<float> nd(0.f, 0.25f);
    std::vector<__half> hx(size_t(A) * bCols);
    for (auto & v : hx) v = __float2half_rn(nd(rng));
    __half * dx = nullptr;
    __nv_bfloat16 * dy = nullptr;
    check_cuda(cudaMalloc(&dx, hx.size() * sizeof(__half)), "bench dx");
    check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(__half), cudaMemcpyHostToDevice), "bench dx h2d");
    check_cuda(cudaMalloc(&dy, size_t(A) * bRows * sizeof(__nv_bfloat16)), "bench dy");

    cudaEvent_t ev0, ev1;
    check_cuda(cudaEventCreate(&ev0), "bench ev0");
    check_cuda(cudaEventCreate(&ev1), "bench ev1");

    auto time_ms = [&](auto fn, int warmup, int reps) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        check_cuda(cudaEventRecord(ev0), "ev0");
        for (int i = 0; i < reps; ++i) fn();
        check_cuda(cudaEventRecord(ev1), "ev1");
        check_cuda(cudaEventSynchronize(ev1), "ev1 sync");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        return double(ms) / reps;
    };

    struct DenseBenchCase { const char * name; uint32_t type; };
    const DenseBenchCase dense_cases[] = {
        {"Q8E(18)", 1020},
        {"K6(7)", tqllm::GGML_Q6_K},
        {"K5(6)", tqllm::GGML_Q5_K},
        {"I8H(15)", tqllm::GGML_Q8_0},
    };
    std::printf("\nBENCH_DENSE_MATVEC [%d x %d] (warmup=10, reps=50)\n", bRows, bCols);
    std::printf("%-10s %10s %10s %10s %10s\n", "Format", "n=1(us)", "n=4(us)", "n=8(us)", "n=16(us)");
    for (const auto & dc : dense_cases) {
        LoadedMatrix lm;
        std::string err;
        if (!load_single_format(dc.type, bRows, bCols, rng, lm, err)) {
            std::printf("%-10s SKIP (%s)\n", dc.name, err.c_str());
            continue;
        }
        double us[4] = {};
        const int ns[4] = {1, 4, 8, 16};
        for (int i = 0; i < 4; ++i) {
            const int n = ns[i];
            us[i] = time_ms([&] { lm.mat.fmt->matvec(lm.mat, dx, dy, n, nullptr); }, 10, 50) * 1e3;
        }
        std::printf("%-10s %10.1f %10.1f %10.1f %10.1f\n", dc.name, us[0], us[1], us[2], us[3]);
    }

    constexpr int eRows = 2048, eCols = 2048;
    std::vector<int> groups_mix(size_t(E) * cap, 0);
    {
        std::vector<int> rem = d1;
        std::vector<std::vector<int>> by_exp{static_cast<size_t>(E)};
        int a = 0;
        while (a < A) {
            for (int z = 0; z < E && a < A; ++z) {
                if (rem[size_t(z)] > 0) {
                    by_exp[size_t(z)].push_back(a);
                    --rem[size_t(z)];
                    ++a;
                }
            }
        }
        for (int z = 0; z < E; ++z)
            for (size_t j = 0; j < by_exp[size_t(z)].size(); ++j)
                groups_mix[size_t(z) * cap + j] = by_exp[size_t(z)][j];
    }
    int * d_counts = nullptr, * d_groups = nullptr;
    int2 * d_tiles = nullptr;
    void * d_yq = nullptr;
    check_cuda(cudaMalloc(&d_counts, size_t(E) * sizeof(int)), "bench counts");
    check_cuda(cudaMalloc(&d_groups, groups_mix.size() * sizeof(int)), "bench groups");
    check_cuda(cudaMalloc(&d_tiles, size_t(tqllm_cuda::mmq_max_tiles(cap, E) + 64) * sizeof(int2)), "bench tiles");
    check_cuda(cudaMalloc(&d_yq, tqllm_cuda::mmq_act_bytes(A, eCols)), "bench yq");
    check_cuda(cudaMemcpy(d_counts, d1.data(), size_t(E) * sizeof(int), cudaMemcpyHostToDevice), "bench counts h2d");
    check_cuda(cudaMemcpy(d_groups, groups_mix.data(), groups_mix.size() * sizeof(int), cudaMemcpyHostToDevice), "bench groups h2d");

    struct ExpBenchCase { const char * name; uint32_t type; bool use_dense_loader; };
    const ExpBenchCase exp_benches[] = {
        {"Q8E(18)", tqllm::GGML_Q8_0, false},
        {"K6(7)", tqllm::GGML_Q6_K, false},
        {"K5(6)", tqllm::GGML_Q5_K, false},
        {"K3(2)", tqllm::GGML_Q3_K, false},
        {"Q2_K(12)", tqllm::GGML_Q2_K, false},
        {"IQ2_XS(9)", tqllm::GGML_IQ2_XS, false},
        {"I8H(15)", tqllm::GGML_Q8_0, true},
    };
    std::printf("\nBENCH_EXPERT_D1 [%d x %d, E=%d, A=%d] (warmup=5, reps=30)\n", eRows, eCols, E, A);
    std::printf("%-10s %4s %12s %12s %12s %8s\n", "Format", "u4h", "k_gemm(us)", "mmq_only(us)", "mmq+q(us)", "Speedup");
    for (const auto & ec : exp_benches) {
        LoadedMatrix lm;
        std::vector<char> raw;
        std::string err;
        bool loaded = ec.use_dense_loader
            ? load_single_format(ec.type, E * eRows, eCols, rng, lm, err)
            : load_expert_bank(ec.type, E, eRows, eCols, rng, lm, raw, err);
        if (!loaded) {
            std::printf("%-10s SKIP (%s)\n", ec.name, err.c_str());
            continue;
        }
        const int u4h = lm.mat.fmt->gemm_f32_id();
        const double k_us = time_ms([&] {
            lm.mat.fmt->expert_gemm(lm.mat, dx, dy, eRows, d_counts, d_groups, cap, E, 1, true, nullptr);
        }, 5, 30) * 1e3;
        if (u4h >= 0 && tqllm_cuda::mmq_supports(u4h, eCols)) {
            const int layout = tqllm_cuda::mmq_act_layout(u4h);
            const int tcap = tqllm_cuda::mmq_max_tiles(cap, E);
            tqllm_cuda::mmq_quantize_act(dx, A, eCols, d_yq, nullptr, layout);
            const double m_only_us = time_ms([&] {
                tqllm_cuda::mmq_expert_gemm(
                    u4h, static_cast<const uint8_t *>(lm.mat.p), lm.mat.aux, false, eRows, eCols,
                    d_counts, d1.data(), d_groups, cap, E, 1, d_yq, A, dy, d_tiles, tcap, nullptr);
            }, 5, 30) * 1e3;
            const double m_tot_us = time_ms([&] {
                tqllm_cuda::mmq_quantize_act(dx, A, eCols, d_yq, nullptr, layout);
                tqllm_cuda::mmq_expert_gemm(
                    u4h, static_cast<const uint8_t *>(lm.mat.p), lm.mat.aux, false, eRows, eCols,
                    d_counts, d1.data(), d_groups, cap, E, 1, d_yq, A, dy, d_tiles, tcap, nullptr);
            }, 5, 30) * 1e3;
            std::printf("%-10s %4d %12.1f %12.1f %12.1f %7.2fx\n",
                        ec.name, u4h, k_us, m_only_us, m_tot_us, k_us / std::max(m_tot_us, 1e-6));
        } else {
            std::printf("%-10s %4d %12.1f %12s %12s %8s\n", ec.name, u4h, k_us, "unsupported", "unsupported", "-");
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_counts);
    cudaFree(d_groups);
    cudaFree(d_tiles);
    cudaFree(d_yq);
    cudaFree(dx);
    cudaFree(dy);
}

}  // namespace

int main(int argc, char ** argv) {
    bool do_bench = false;
    bool strict_width = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--strict-width") == 0) strict_width = true;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    tqllm::skip_test_without_mma("exact-invariance");

    const auto t0 = std::chrono::steady_clock::now();
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 0.25f);

    // Deterministic input buffer [kMaxN x kCols] and 4 randomized interference input buffers.
    std::vector<__half> h_x(size_t(kMaxN) * kCols);
    std::vector<float> h_xf(size_t(kMaxN) * kCols);
    for (size_t i = 0; i < h_x.size(); ++i) {
        const float v = nd(rng);
        h_xf[i] = v;
        h_x[i] = __float2half_rn(v);
    }
    __half * dx_det = nullptr;
    float * dx_det_f = nullptr;
    check_cuda(cudaMalloc(&dx_det, h_x.size() * sizeof(__half)), "cudaMalloc dx_det");
    check_cuda(cudaMemcpy(dx_det, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice), "memcpy dx_det");
    check_cuda(cudaMalloc(&dx_det_f, h_xf.size() * sizeof(float)), "cudaMalloc dx_det_f");
    check_cuda(cudaMemcpy(dx_det_f, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy dx_det_f");

    std::vector<__half *> dx_rand(4, nullptr);
    std::vector<float *> dx_rand_f(4, nullptr);
    for (size_t b = 0; b < dx_rand.size(); ++b) {
        for (size_t i = 0; i < h_x.size(); ++i) {
            const float v = nd(rng);
            h_xf[i] = v;
            h_x[i] = __float2half_rn(v);
        }
        check_cuda(cudaMalloc(&dx_rand[b], h_x.size() * sizeof(__half)), "cudaMalloc dx_rand");
        check_cuda(cudaMemcpy(dx_rand[b], h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice), "memcpy dx_rand");
        check_cuda(cudaMalloc(&dx_rand_f[b], h_xf.size() * sizeof(float)), "cudaMalloc dx_rand_f");
        check_cuda(cudaMemcpy(dx_rand_f[b], h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy dx_rand_f");
    }

    __nv_bfloat16 * dy = nullptr;
    check_cuda(cudaMalloc(&dy, size_t(kMaxN) * kRows * sizeof(__nv_bfloat16)), "cudaMalloc dy");

    struct FormatCase {
        std::string name;
        uint32_t type;
    };
    const std::vector<FormatCase> cases = {
        {"Q4_0", tqllm::GGML_Q4_0},
        {"Q4_1", tqllm::GGML_Q4_1},
        {"Q4_K", tqllm::GGML_Q4_K},
        {"Q5_0", tqllm::GGML_Q5_0},
        {"Q5_1", tqllm::GGML_Q5_1},
        {"Q5_K", tqllm::GGML_Q5_K},
        {"Q6_K", tqllm::GGML_Q6_K},
        {"Q8_0", tqllm::GGML_Q8_0},
        {"Q2_K", tqllm::GGML_Q2_K},
        {"Q3_K", tqllm::GGML_Q3_K},
        {"IQ1_S", tqllm::GGML_IQ1_S},
        {"IQ1_M", tqllm::GGML_IQ1_M},
        {"IQ2_XXS", tqllm::GGML_IQ2_XXS},
        {"IQ2_XS", tqllm::GGML_IQ2_XS},
        {"IQ2_S", tqllm::GGML_IQ2_S},
        {"IQ3_XXS", tqllm::GGML_IQ3_XXS},
        {"IQ3_S", tqllm::GGML_IQ3_S},
        {"IQ4_NL", tqllm::GGML_IQ4_NL},
        {"IQ4_XS", tqllm::GGML_IQ4_XS},
        {"TQ3_4S", tqllm::GGML_TQ3_4S},
        {"TQ3", tqllm::GGML_TQ3},
        {"TQ4", tqllm::GGML_TQ4},
        {"TQV12", tqllm::GGML_TQV12},
        {"TQT", tqllm::GGML_TQT},
        {"MXFP4", tqllm::GGML_MXFP4},
        {"NVFP4", tqllm::GGML_NVFP4},
        {"NVFP4G", tqllm::GGML_NVFP4G},
        {"FP8T", tqllm::GGML_FP8T},
        {"MXFP8", tqllm::GGML_MXFP8},
        {"FQ4", tqllm::GGML_FQ4},
        {"BF16", tqllm::GGML_BF16},
        {"F16", tqllm::GGML_F16},
        {"FITQ_T2", tqllm::GGML_FITQ_T2},
        {"FITQ_T2P5", tqllm::GGML_FITQ_T2P5},
        {"FITQ_T3", tqllm::GGML_FITQ_T3},
        {"FITQ_T3P5", tqllm::GGML_FITQ_T3P5},
        {"FITQ_T4", tqllm::GGML_FITQ_T4},
        {"FITQ_T5", tqllm::GGML_FITQ_T5},
        {"FITQ_T6", tqllm::GGML_FITQ_T6},
        {"FITQ_PLAIN8", tqllm::GGML_FITQ_PLAIN8},
        {"FITQ2_PLAIN8", tqllm::GGML_FITQ2_PLAIN8},
        {"FITQ2_FQ0P5", tqllm::GGML_FITQ2_FQ0P5},
        {"FITQ2_FQ0P75", tqllm::GGML_FITQ2_FQ0P75},
        {"FITQ2_FQ1", tqllm::GGML_FITQ2_FQ1},
        {"FITQ2_FQ1P25", tqllm::GGML_FITQ2_FQ1P25},
        {"FITQ2_FQ1P5", tqllm::GGML_FITQ2_FQ1P5},
        {"FITQ2_FQ1P75", tqllm::GGML_FITQ2_FQ1P75},
        {"FITQ2_FQ2", tqllm::GGML_FITQ2_FQ2},
        {"FITQ2_FQ2P5", tqllm::GGML_FITQ2_FQ2P5},
        {"FITQ2_FQ3", tqllm::GGML_FITQ2_FQ3},
        {"FITQ2_FQ3P5", tqllm::GGML_FITQ2_FQ3P5},
        {"FITQ2_FQ4", tqllm::GGML_FITQ2_FQ4},
        {"FITQ2_FQ4P5", tqllm::GGML_FITQ2_FQ4P5},
        {"FITQ2_FQ5", tqllm::GGML_FITQ2_FQ5},
        {"FITQ2_FQ5P5", tqllm::GGML_FITQ2_FQ5P5},
        {"FITQ2_FQ6", tqllm::GGML_FITQ2_FQ6},
    };

    constexpr int kWidths[4] = {2, 4, 8, 16};
    auto has_width_fail = [&](const AuditRow & r) {
        for (int wi = 0; wi < 4; ++wi)
            if (r.max_exact >= kWidths[wi] && r.width_diff[wi] != 0) return true;
        return false;
    };

    std::vector<AuditRow> rows;
    int hard_fails = 0;
    int audit_diffs = 0;

    auto record_row = [&](AuditRow r) {
        if (!r.skipped) {
            if (r.hist_n1_diff || r.hist_n4_diff || r.repeat100_diff) ++hard_fails;
            const bool any_w = (r.width_diff[0] || r.width_diff[1] || r.width_diff[2] || r.width_diff[3]);
            if (any_w) ++audit_diffs;
            if (has_width_fail(r)) ++hard_fails;
        }
        rows.push_back(std::move(r));
    };

    std::mt19937 fitq_rng(4201);
    for (const auto & fc : cases) {
        const bool is_fitq = (fc.type >= tqllm::GGML_FITQ_T2 && fc.type <= tqllm::GGML_FITQ_PLAIN8) ||
                             tqllm::gguf_is_fitq2_dense(fc.type);
        std::mt19937 & case_rng = is_fitq ? fitq_rng : rng;
        LoadedMatrix lm;
        std::string err;
        if (!load_single_format(fc.type, kRows, kCols, case_rng, lm, err)) {
            AuditRow skip;
            skip.label = fc.name;
            skip.type = fc.type;
            skip.skipped = true;
            skip.note = err;
            rows.push_back(std::move(skip));
            continue;
        }
        record_row(audit_matrix(fc.name, fc.type, lm, dx_det, dx_rand, dy, case_rng));
        if (lm.mat.fmt->has_a8()) {
            record_row(audit_matrix_a8(fc.name + "(A8)", fc.type, lm, dx_det_f, dx_rand_f, dy, case_rng));
        }
    }

    // Mixed UD-* composite pair: Q5_K + IQ4_XS.
    {
        LoadedMatrix lm;
        std::string err;
        if (load_ud_composite(tqllm::GGML_Q5_K, tqllm::GGML_IQ4_XS, kRows, kCols, rng, lm, err)) {
            record_row(audit_matrix("UD-Q5K+IQ4XS", 1100, lm, dx_det, dx_rand, dy, rng));
        } else {
            AuditRow skip;
            skip.label = "UD-Q5K+IQ4XS";
            skip.type = 1100;
            skip.skipped = true;
            skip.note = err;
            rows.push_back(std::move(skip));
        }
    }

    cudaFree(dy);
    cudaFree(dx_det);
    cudaFree(dx_det_f);
    for (auto * p : dx_rand) cudaFree(p);
    for (auto * p : dx_rand_f) cudaFree(p);

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("EXACT_INVARIANCE SCOREBOARD [512 x 2048] (%.3f s)\n", elapsed_s);
    std::printf("%-14s %4s %5s %7s %7s %7s %12s %12s %12s %12s  %s\n",
                "Format", "Type", "MaxEx", "HistN1", "HistN4", "Rep100",
                "N2(diff/ULP)", "N4(diff/ULP)", "N8(diff/ULP)", "N16(diff/ULP)", "Status");
    std::printf("--------------------------------------------------------------------------------------------------------------------------\n");
    for (const auto & r : rows) {
        if (r.skipped) {
            std::printf("%-14s %4u %5s %7s %7s %7s %12s %12s %12s %12s  SKIP (%s)\n",
                        r.label.c_str(), r.type, "-", "-", "-", "-", "-", "-", "-", "-", r.note.c_str());
            continue;
        }
        const bool hist_ok = (r.hist_n1_diff == 0 && r.hist_n4_diff == 0 && r.repeat100_diff == 0);
        const bool width_ok = (r.width_diff[0] == 0 && r.width_diff[1] == 0 && r.width_diff[2] == 0 && r.width_diff[3] == 0);
        const bool width_fail = has_width_fail(r);
        const char * status = !hist_ok ? "FAIL_HIST" : (width_fail ? "FAIL_WIDTH" : (width_ok ? "EXACT" : "AUDIT_WIDTH_DIFF"));
        char c2[24], c4[24], c8[24], c16[24];
        auto fmt_col = [&](char * dst, size_t n, int wi) {
            if (r.width_skip[wi] && r.max_exact < kWidths[wi]) std::snprintf(dst, n, "-");
            else std::snprintf(dst, n, "%zu/%d", r.width_diff[wi], r.width_ulp[wi]);
        };
        fmt_col(c2, sizeof(c2), 0);
        fmt_col(c4, sizeof(c4), 1);
        fmt_col(c8, sizeof(c8), 2);
        fmt_col(c16, sizeof(c16), 3);
        std::printf("%-14s %4u %5d %7zu %7zu %7zu %12s %12s %12s %12s  %s\n",
                    r.label.c_str(), r.type, r.max_exact, r.hist_n1_diff, r.hist_n4_diff, r.repeat100_diff,
                    c2, c4, c8, c16, status);
    }
    const bool dense_fail = hard_fails || (strict_width && audit_diffs);
    std::printf("EXACT_INVARIANCE %s (hard_fails=%d, width_audit_diffs=%d%s, elapsed=%.3fs)\n",
                dense_fail ? "FAIL" : "PASS", hard_fails, audit_diffs, strict_width ? ", strict_width=on" : "", elapsed_s);

    // Condition 4: sm_80+ solo-vs-mixed expert-pass invariance.
    const auto t1 = std::chrono::steady_clock::now();
    struct ExpertCase {
        std::string name;
        uint32_t type;
        int cols;
    };
    const std::vector<ExpertCase> exp_cases = {
        {"Q2_K", tqllm::GGML_Q2_K, 512},
        {"Q3_K", tqllm::GGML_Q3_K, 512},
        {"Q4_K", tqllm::GGML_Q4_K, 512},
        {"Q5_K", tqllm::GGML_Q5_K, 512},
        {"Q6_K", tqllm::GGML_Q6_K, 512},
        {"Q8_0", tqllm::GGML_Q8_0, 512},
        {"IQ1_M", tqllm::GGML_IQ1_M, 512},
        {"IQ2_XS", tqllm::GGML_IQ2_XS, 512},
        {"IQ3_XXS", tqllm::GGML_IQ3_XXS, 512},
        {"IQ3_S", tqllm::GGML_IQ3_S, 512},
        {"IQ4_NL", tqllm::GGML_IQ4_NL, 512},
        {"IQ4_XS", tqllm::GGML_IQ4_XS, 512},
        {"FNT4/512", tqllm::GGML_FNT4G512, 512},
        {"FNT5/512", tqllm::GGML_FNT5G512, 512},
        {"FNT6/512", tqllm::GGML_FNT6G512, 512},
        {"FNT7/512", tqllm::GGML_FNT7G512, 512},
        {"FNT5/640", tqllm::GGML_FNT5, 640},
        {"FNT5X/640", tqllm::GGML_FNT5X, 640},
        {"TQT-experts", tqllm::GGML_TQT, 512},
        {"FITQ-experts", tqllm::GGML_FITQ_EXPS, 512},
    };
    std::vector<ExpertAuditRow> exp_rows;
    int exp_fails = 0;
    for (const auto & ec : exp_cases) {
        ExpertAuditRow er = audit_expert_format(ec.name, ec.type, ec.cols, rng);
        if (!er.skipped) {
            if (er.mv_solo_diff || er.dedup_solo_diff || er.gemm_hist_diff || er.gemm_solo_diff ||
                er.mmq_hist_diff || er.mmq_solo_diff || er.mmq_req_fail) {
                ++exp_fails;
                ++hard_fails;
            }
        }
        exp_rows.push_back(std::move(er));
    }
    const double exp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::printf("\nEXPERT_SOLO_VS_MIXED SCOREBOARD (rows=128/96, %.3f s)\n", exp_s);
    std::printf("%-13s %4s %4s %10s %10s %8s %10s %8s %10s %9s  %s\n",
                "Format", "Type", "u4h", "Mv(d/ULP)", "Dd2(d/ULP)", "GemmHist", "Gemm(d/ULP)", "MmqHist", "Mmq(d/ULP)", "MmqRelRms", "Status");
    std::printf("---------------------------------------------------------------------------------------------------------------------------\n");
    for (const auto & r : exp_rows) {
        if (r.skipped) {
            std::printf("%-13s %4u %4d %10s %10s %8s %10s %8s %10s %9s  SKIP (%s)\n",
                        r.label.c_str(), r.type, r.u4h, "-", "-", "-", "-", "-", "-", "-", r.note.c_str());
            continue;
        }
        char cmv[24], cdd[24], cgm[24], cmm[24], crms[24];
        std::snprintf(cmv, sizeof(cmv), "%zu/%d", r.mv_solo_diff, r.mv_solo_ulp);
        std::snprintf(cdd, sizeof(cdd), "%zu/%d", r.dedup_solo_diff, r.dedup_solo_ulp);
        std::snprintf(cgm, sizeof(cgm), "%zu/%d", r.gemm_solo_diff, r.gemm_solo_ulp);
        std::snprintf(cmm, sizeof(cmm), "%zu/%d", r.mmq_solo_diff, r.mmq_solo_ulp);
        if (r.mmq_rel_rms >= 0.0) std::snprintf(crms, sizeof(crms), "%.2e", r.mmq_rel_rms);
        else std::snprintf(crms, sizeof(crms), "-");
        const bool ok = !r.mv_solo_diff && !r.dedup_solo_diff && !r.gemm_hist_diff && !r.gemm_solo_diff &&
                        !r.mmq_hist_diff && !r.mmq_solo_diff && !r.mmq_req_fail;
        std::printf("%-13s %4u %4d %10s %10s %8zu %10s %8zu %10s %9s  %s%s%s\n",
                    r.label.c_str(), r.type, r.u4h, cmv, cdd, r.gemm_hist_diff, cgm, r.mmq_hist_diff, cmm, crms,
                    ok ? "EXACT" : (r.mmq_req_fail ? "FAIL" : "DIFF"),
                    r.mmq_note.empty() ? "" : " ", r.mmq_note.c_str());
    }
    std::printf("EXPERT_SOLO_VS_MIXED %s (fails=%d, elapsed=%.3fs)\n", exp_fails ? "FAIL" : "PASS", exp_fails, exp_s);
    if (do_bench) run_bench(rng);
    return (hard_fails || (strict_width && audit_diffs)) ? 1 : 0;
}
