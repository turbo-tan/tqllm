// Prefill FP8 / MXFP8 GEMM steps (fp8_gemm.hpp): weights cached in FP8 or dequantised per call, BF16 output written
// directly by the MXFP8 GEMM when the shape allows it.
#include "qwen35_engine.hpp"

namespace tqllm {
namespace qwen35_detail {

bf16 * Qwen35Engine::mx_direct_out(const Mat & m, bf16 * out, int n, int ldo) const {
    if (!fp8 || !fp8->mxfp8() || !out || gemm_pad_rows(n, NBUF) != n || (ldo & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(out) & 15) != 0) return nullptr;
    if (const auto * ps = m.fmt->parts()) {
        for (const auto & p : *ps) if ((p.rows & 7) != 0 || (p.cols & 31) != 0) return nullptr;
    } else if ((m.cols & 31) != 0) return nullptr;
    return out;
}

void Qwen35Engine::fp8_gemm_step(const Mat & m, int np, int ldo, int r_off, bf16 * mx_out) {
    const bool res = fp8->cached(m.p);
    if (!res) m.fmt->dequant_h(m, gemm_w.as<__half>(), stream);
    if (!fp8_x_ready) { fp8->quant_x(v_xh.as<__half>(), m.cols, np, m.cols, stream); fp8_x_ready = true; }
    const __half * w = res ? nullptr : gemm_w.as<__half>();
    if (fp8->mxfp8() && mx_out) { fp8->gemm_bf16(m.p, w, m.rows, m.cols, np, mx_out + r_off, ldo, stream); fp8_direct_bf16 = true; }
    else fp8->gemm(m.p, w, m.rows, m.cols, np, gemm_c.as<__half>() + r_off, ldo, fp8->mxfp8() ? nullptr : fp8_sw.as<float>() + r_off, stream);
    fp8_used = true;
}

}  // namespace qwen35_detail
}  // namespace tqllm
