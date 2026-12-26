// Weight-format contract (src/formats/weight/format_contract.hpp) over every registered GGUF weight format: GPU dequant_h
// against the CPU reference and matvec against a double dot, both passes. A registered format with no CPU reference is a
// contract gap. Also checks small-scale (subnormal FP16 step) decode for all 6 IQ formats previously in contract_known_gap.
#include "formats/weight/format_contract.hpp"
#include "formats/weight/dequant.hpp"
#include "device_caps.hpp"
#include "gguf.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int check_iq_small_scale(uint32_t type, std::mt19937 & rng) {
    const auto * f = tqllm::weight_format(type);
    if (!f) return 1;
    constexpr int kRows = 16, kCols = 512;
    std::vector<char> raw(tqllm::gguf_tensor_bytes(type, {uint64_t(kCols), uint64_t(kRows)}, "w"));
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (auto & c : raw) c = char(byte_dist(rng));
    uint64_t bw = 0, bpb = 0;
    if (!tqllm::gguf_block_layout(type, bw, bpb) || bw != 256) return 1;
    // Normal FP16 d = 1.224e-4 (0x0803): subblock step = d * 0.5 * 0.25 or 0.125 * d is FP16-subnormal,
    // which used to trigger 16x-64x DC bias before u4h_pow2_sm.
    const uint16_t d_bits = 0x0803u;
    const size_t nblk = raw.size() / size_t(bpb);
    for (size_t b = 0; b < nblk; ++b) {
        char * p = raw.data() + b * size_t(bpb);
        if (type == tqllm::GGML_IQ1_M) {
            for (int k = 0; k < 4; ++k) {
                uint16_t sv = 0;
                std::memcpy(&sv, p + 48 + k * 2, 2);
                // keep subblock scale fields = 0 so dl = d and 0.125*dl is subnormal
                sv = uint16_t(((d_bits >> (k * 4)) & 0xFu) << 12);
                std::memcpy(p + 48 + k * 2, &sv, 2);
            }
        } else {
            std::memcpy(p, &d_bits, 2);
            if (type == tqllm::GGML_IQ2_XXS) {
                for (int ib = 0; ib < 8; ++ib) p[2 + ib * 8 + 7] = char(uint8_t(p[2 + ib * 8 + 7]) & 0x0Fu);
            } else if (type == tqllm::GGML_IQ3_XXS) {
                for (int ib = 0; ib < 8; ++ib) p[2 + 64 + ib * 4 + 3] = char(uint8_t(p[2 + 64 + ib * 4 + 3]) & 0x0Fu);
            } else if (type == tqllm::GGML_IQ2_XS) {
                std::memset(p + 2 + 64, 0, 8);
            } else if (type == tqllm::GGML_IQ2_S) {
                std::memset(p + 2 + 64 + 8, 0, 8);
            } else if (type == tqllm::GGML_IQ1_S) {
                for (int ib = 0; ib < 8; ++ib) {
                    uint16_t qh = 0;
                    std::memcpy(&qh, p + 2 + 32 + ib * 2, 2);
                    qh &= 0x8FFFu;  // scale bits (12..14) = 0 -> dl = d
                    std::memcpy(p + 2 + 32 + ib * 2, &qh, 2);
                }
            }
        }
    }
    std::vector<float> ref(size_t(kRows) * kCols);
    tqllm::dequantize_host_rows(type, raw.data(), raw.size(), ref.data(), kRows, kCols);
    std::vector<void *> keep;
    tqllm::Upload up = [&](const void * h, size_t n) -> const void * {
        void * p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("cudaMalloc");
        if (cudaMemcpy(p, h, n, cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("cudaMemcpy");
        keep.push_back(p);
        return p;
    };
    const tqllm::Mat m = f->load(raw, kRows, kCols, up, nullptr);
    __half * dh = nullptr;
    if (cudaMalloc(&dh, ref.size() * sizeof(__half)) != cudaSuccess) return 1;
    m.fmt->dequant_h(m, dh, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(dh); for (void * p : keep) cudaFree(p); return 1; }
    std::vector<__half> got(ref.size());
    cudaMemcpy(got.data(), dh, got.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaFree(dh);
    for (void * p : keep) cudaFree(p);
    // Without DC bias, every element at d=0x0803 (sc=0) is within <= 2 FP16 ULPs of ref
    // (old code hits 6 ULPs on IQ1_S/M, 17 ULPs on IQ2_*, and 34 ULPs on IQ3_XXS).
    auto ulps_f16 = [](__half a, __half b) {
        uint16_t x = 0, y = 0;
        std::memcpy(&x, &a, 2);
        std::memcpy(&y, &b, 2);
        auto ord = [](uint16_t v) { return (v & 0x8000u) ? -int(v & 0x7fffu) : int(v); };
        return std::abs(ord(x) - ord(y));
    };
    int worst_ulp = 0;
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const int u = ulps_f16(got[i], __float2half_rn(ref[i]));
        worst_ulp = std::max(worst_ulp, u);
        if (u > 2) ++bad;
    }
    std::printf("%s %-10s type %3u small-scale d=0x%04x: worst_ulp=%d (%zu bad / %zu)\n",
                bad ? "FAIL" : "ok  ", f->name(), type, d_bits, worst_ulp, bad, ref.size());
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    tqllm::skip_test_without_mma("format_contract");
    std::mt19937 rng(11);
    int tested = 0, fails = 0;
    std::vector<uint32_t> types;
    for (uint32_t type = 0; type < 64; ++type) types.push_back(type);
    types.push_back(tqllm::GGML_TQV12);  // TQLLM-only ids with a CPU reference
    types.push_back(tqllm::GGML_TQT);
    for (uint32_t type = tqllm::GGML_FITQ_T2; type <= tqllm::GGML_FITQ_PLAIN8; ++type) types.push_back(type);
    for (const uint32_t type : types) {
        const auto * f = tqllm::weight_format(type);
        if (!f) continue;
        for (int pass = 0; pass < 2; ++pass) {
            const auto r = tqllm::contract_pass(type, *f, nullptr, pass, rng);
            if (!r.error.empty()) {
                std::printf("FAIL %-10s type %3u: %s\n", f->name(), type, r.error.c_str());
                ++fails; break;
            }
            std::printf("%s %-10s type %3u pass %c: dequant %zu values, %zu > 1 ulp (worst %d, max |diff| / group max %.2e); matvec rel-rms %.2e over %d rows\n",
                        r.gap ? "GAP " : r.ok ? "ok  " : "FAIL", f->name(), type, pass ? 'B' : 'A', r.compared, r.bad, r.worst_ulp, r.worst_rel,
                        r.matvec_rel, r.rows_used);
            fails += (!r.ok || r.gap);
        }
        ++tested;
    }
    for (const uint32_t type : {uint32_t(tqllm::GGML_IQ2_XXS), uint32_t(tqllm::GGML_IQ2_XS), uint32_t(tqllm::GGML_IQ3_XXS),
                                uint32_t(tqllm::GGML_IQ1_S), uint32_t(tqllm::GGML_IQ2_S), uint32_t(tqllm::GGML_IQ1_M)}) {
        fails += check_iq_small_scale(type, rng);
    }
    std::printf("FORMAT_CONTRACT %s (%d formats)\n", fails ? "FAIL" : "PASS", tested);
    return fails ? 1 : 0;
}
