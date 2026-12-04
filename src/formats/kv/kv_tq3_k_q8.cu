#include "kv_tq3_attn.cuh"  // split from kv_tq3.cu: attention with Q8 keys, every V codec

namespace tqllm_cuda {
// TqCache stand-in segment: the stand-in rows are Q8KV256 records (rotated int8, fp16 scale per 32; keys in the TQ3_0
// basis), so the main kernel reads them as the Q8 / Q8 codec pair with a per-row bias and every query over the same n
// rows. Row splits write to split_buf and attn_compact_merge_k folds them into the slot (the partial layout of part is
// unchanged: one slot per stand-in segment).
constexpr int CMP_MAXS = 32;
__global__ void __launch_bounds__(256) attn_compact_merge_k(const float * sbuf, int splits, float * part, int ps, int slot) {
    constexpr int DIM = 256;
    const int r = blockIdx.x, t = threadIdx.x;  // r = z * heads + h
    const float * sp = sbuf + int64_t(r) * splits * (DIM + 2);
    float M = -1e30f;
    for (int s2 = 0; s2 < splits; ++s2)
        if (sp[s2 * (DIM + 2) + DIM + 1] > 0.f) M = fmaxf(M, sp[s2 * (DIM + 2) + DIM]);
    float L = 0.f, A = 0.f;
    for (int s2 = 0; s2 < splits; ++s2) {
        const float l = sp[s2 * (DIM + 2) + DIM + 1];
        if (!(l > 0.f)) continue;
        const float f = __expf(sp[s2 * (DIM + 2) + DIM] - M);
        L += l * f, A += sp[s2 * (DIM + 2) + t] * f;
    }
    float * pp = part + (int64_t(r) * ps + slot) * (DIM + 2);
    pp[t] = A;
    if (t == 0) pp[DIM] = M, pp[DIM + 1] = L;
}

size_t kv_compact_split_floats(int nver, int heads) { return size_t(nver) * heads * CMP_MAXS * (256 + 2); }

void compact_partial(const __nv_bfloat16 * q, const KvCompactSeg & c, float * part, int nq, int h, int kh,
                            float scale, int ps, int slot, cudaStream_t s) {
    static int sms = 0;
    if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), sms = sms ? sms : 32;
    const bool mq = (h / kh) * nq <= 64;
    const int qtiles = ((h / kh) * nq + (mq ? 64 : 128) - 1) / (mq ? 64 : 128);
    int splits = std::clamp(2 * sms / (kh * qtiles), 1, CMP_MAXS);  // the row count is on the device: splits do not depend on it
    if (!c.split_buf || int64_t(nq) * h * splits > c.split_cap) splits = 1;
    float * dst = splits > 1 ? c.split_buf : part;
    const int cst = splits > 1 ? splits : ps, off = splits > 1 ? 0 : slot;
    const auto * k = reinterpret_cast<const uint8_t *>(c.k), * v = reinterpret_cast<const uint8_t *>(c.v);
    if (mq) tq3_launch<4, kvc::Q8, kvc::Q8, 1>(q, k, v, nullptr, dst, c.n, nq, h, kh, scale, splits, s, nullptr, 0, 0, nullptr, cst, c.bias, 1, off);
    else tq3_launch<8, kvc::Q8, kvc::Q8>(q, k, v, nullptr, dst, c.n, nq, h, kh, scale, splits, s, nullptr, 0, 0, nullptr, cst, c.bias, 1, off);
    if (splits > 1) attn_compact_merge_k<<<nq * h, 256, 0, s>>>(c.split_buf, splits, part, ps, slot);
}

TQ_KV_K(kvc::Q8);
}  // namespace tqllm_cuda
