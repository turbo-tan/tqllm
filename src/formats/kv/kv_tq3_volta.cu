// TQ3_0 K + V attention below sm_80 (attention_kv_split routes here): the Volta kernels (attn_volta.cuh) with partials
// and outputs in the rotated basis; the merges, the in-block tree part and the inverse rotation are kv_tq3.cu's SIMT kernels.
#include "attention_gen.cuh"
#include "attn_volta.cuh"
#include "common.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
void tq3_blk_merge(const __nv_bfloat16 * q, const uint8_t * k, const uint8_t * v, const float * part, const int * dseq0,
                   const int * par, int nq, int h, int kh, float scale, int nsplit, int pstride, __nv_bfloat16 * y, cudaStream_t s);
void tq3_inverse(__nv_bfloat16 * y, int nq, int h, cudaStream_t s);

void volta_tq3(const __nv_bfloat16 * q, const uint8_t * k, const uint8_t * v, __nv_bfloat16 * y, float * part, const int * dseq0,
               int nq, int h, int kh, float scale, int nsplit, cudaStream_t s, const int * par, const int * dep,
               const int32_t * qsa_sel, int qsa_from, bool qsa_mixed) {
    const int maxr = tqllm_dev::smem_optin() >= 71680 ? 48 : 32;  // Volta kernel rows: 48 on V100 (96 KB), 32 on Turing (64 KB)
    const int g = h / kh, qmax = maxr / g, ps = nsplit + 1;
    if (g > maxr) throw std::invalid_argument("TQ3 attention (Volta): more than 48 query heads per KV head");
    if (par) {  // cache part in launches of <= 48 rows with one split count (width independent), then the block part
        if (qsa_sel && (nq > 8 && !dep)) throw std::invalid_argument("QSA attention: a two-part verify block");
        if (!qsa_sel || qsa_mixed)
            for (int z0 = 0; z0 < nq; z0 += qmax)
                volta_mq_part(q + int64_t(z0) * h * 256, k, v, nullptr, nullptr, VoltaKv::tq3, part + int64_t(z0) * h * ps * (256 + 2),
                              dseq0, std::min(qmax, nq - z0), h, kh, scale, nsplit, 0, ps, 1, dep ? dep + z0 : nullptr, nullptr, 0, 1, s);
        if (qsa_sel)
            volta_mq_part(q, k, v, nullptr, nullptr, VoltaKv::tq3, part, dseq0, nq, h, kh, scale, nsplit, 0, ps, 1, dep, qsa_sel, qsa_from, nq, s);
        tq3_blk_merge(q, k, v, part, dseq0, par, nq, h, kh, scale, nsplit, ps, y, s);
        return;
    }
    if (g * nq > 64) {
        volta_prefill(q, k, v, y, dseq0, nq, h, kh, scale, true, VoltaKv::tq3, s);
    } else {
        for (int z0 = 0; z0 < nq; z0 += qmax) {
            const int nz = std::min(qmax, nq - z0);
            const int64_t off = int64_t(z0) * h * 256;
            volta_mq_part(q + off, k, v, nullptr, nullptr, VoltaKv::tq3, part, dseq0, nz, h, kh, scale, nsplit, z0, nsplit, 0, nullptr,
                          nullptr, 0, 1, s);
            attention_merge256(part, y + off, nsplit, h, nz, s);
        }
    }
    tq3_inverse(y, nq, h, s);
}

}  // namespace tqllm_cuda
