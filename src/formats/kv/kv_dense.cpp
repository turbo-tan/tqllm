#include "kv_format.hpp"
#include "kv_qsa.cuh"
#include "kv_records.hpp"
#include "attention_gen.cuh"
#include "kv_dense.cuh"

#include <algorithm>
#include <stdexcept>
#include <cstdlib>

namespace tqllm::formats {
namespace {
// BF16 K/V (default; also readable by the single-token step path).
struct KvBf16 final : KvFormat {
    const char * name() const override { return "bf16"; }
    KvCodecs codecs() const override { return {{KvCodecId::Bf16, KvBasis::Raw}, {KvCodecId::Bf16, KvBasis::Raw}}; }
    KvFormatInfo info() const override {
        return {"bf16", codecs(), KvLossKind::Lossless, {true}, {{KvModelFamily::Qwen4, true, 0}}};
    }
    bool selected_ok() const override { return true; }
    void attend_selected(const KvSelected & a) const override {
        const auto * k = static_cast<const __nv_bfloat16 *>(a.keys);
        const auto * v = static_cast<const __nv_bfloat16 *>(a.values);
        const tqllm_cuda::QsaDeviceSelection sel{a.positions, a.valid, a.width};
        if ((a.scores && a.inv) || (a.kernel_tokens() >= 32 && tqllm_cuda::qsa_tc_ok(a.heads, a.kvheads, a.head_dim)))  // grouped: K/V read once per kv head
            tqllm_cuda::qsa_attention_grouped(a.query, k, v, sel, a.scores, a.inv, a.output, a.tokens, a.first_cells, a.heads, a.kvheads, a.head_dim, a.stream, a.any_host);
        else
            tqllm_cuda::qsa_attention_direct(a.query, k, v, sel, a.output, a.tokens, a.first_cells, a.heads, a.kvheads, a.head_dim, a.stream, a.kernel_tokens());
    }
    KvProvenance provenance() const override { return {"BF16 K and V (reference format, also read by the single-token path)"}; }
    bool compressed() const override { return false; }
    bool tree_ok() const override { return true; }
    bool qsa_ok() const override { return true; }
    size_t key_bytes(int64_t c, int kvh, int hd) const override { return size_t(c) * kvh * hd * 2; }
    size_t value_bytes(int64_t c, int kvh, int hd) const override { return size_t(c) * kvh * hd * 2; }
    void write_and_attend(const KvStep & a) const override {
        auto * kc = static_cast<__nv_bfloat16 *>(a.kc), * vc = static_cast<__nv_bfloat16 *>(a.vc);
        tqllm_cuda::cache_write_multi(a.k0, a.k0 + a.kvheads * a.head_dim, a.ts, a.n, kc, vc, a.dpos, a.kvheads,
                                      a.head_dim, a.stream);
        if (a.head_dim == 128) {
            if (a.par) throw std::invalid_argument("128-dimensional BF16 KV does not support tree masks");
            tqllm_cuda::attention_gen128(a.q, kc, vc, a.o, a.part, a.dpos, a.n, int(a.context), a.heads, a.kvheads,
                                        a.scale, true, 0, a.stream);
            return;
        }
        if (a.par && a.qsa_sel) {
            tqllm_cuda::attention_mq256_qsa(a.q, kc, vc, a.o, a.part, a.dpos + 1, a.n, a.heads, a.kvheads, a.scale, a.split,
                                            a.stream, a.par, a.dep, a.qsa_sel, a.qsa_from, a.qsa_mixed);
            return;
        }
        if (a.par) {  // tree / chain verify block: cache part + in-block ancestors (n <= 8)
            tqllm_cuda::attention_mq256(a.q, kc, vc, a.o, a.part, a.dpos + 1, a.n, a.heads, a.kvheads, a.scale, a.split,
                                        a.stream, 0, a.par, a.dep);
            return;
        }
        if (a.n > a.nver) {  // prefill chunk: the partials buffer holds >= n queries x 1 split
            tqllm_cuda::attention_mq256_prefill(a.q, kc, vc, a.o, a.part,
                                                size_t(tqllm_cuda::attention_mq_partial_floats(a.heads, a.n, 1)),
                                                a.dpos + 1, a.n, a.heads, a.kvheads, a.scale, a.split, a.stream);
            return;
        }
        for (int off = 0; off < a.n; off += 8) {
            const size_t qoff = size_t(off) * a.heads * a.head_dim;
            tqllm_cuda::attention_mq256(a.q + qoff, kc, vc, a.o + qoff, a.part, a.dpos + 1, std::min(8, a.n - off),
                                        a.heads, a.kvheads, a.scale, a.split, a.stream, off);
        }
    }
};

}  // namespace
class KvQsaQuant final : public KvFormat {
    std::string name_, summary_;
    tqllm_cuda::QsaKvKind k_kind_, v_kind_;
public:
    KvQsaQuant(std::string n, std::string s, tqllm_cuda::QsaKvKind kk, tqllm_cuda::QsaKvKind vk)
        : name_(std::move(n)), summary_(std::move(s)), k_kind_(kk), v_kind_(vk) {}
    const char * name() const override { return name_.c_str(); }
    KvCodecs codecs() const override {
        auto side = [](tqllm_cuda::QsaKvKind k) -> KvSideCodec {
            switch (k) {
                case tqllm_cuda::QsaKvKind::Bf16: return {KvCodecId::Bf16, KvBasis::Raw};
                case tqllm_cuda::QsaKvKind::Q8: return {KvCodecId::RawQ8, KvBasis::Raw};
                case tqllm_cuda::QsaKvKind::Q4: return {KvCodecId::RawQ4, KvBasis::Raw};
            }
            return {};
        };
        return {side(k_kind_), side(v_kind_)};
    }
    KvFormatInfo info() const override {
        KvFormatInfo out{name_, codecs(), KvLossKind::Measured, {true}, {}};
        if (name_ == "qsa-q8") {
            out.quality = {{KvModelFamily::Qwen4, true, 1}};
        } else if (name_ == "qsa-q8q4") {
            out.quality = {{KvModelFamily::Qwen4, true, 2}};
        }
        return out;
    }
    KvProvenance provenance() const override { return {summary_.c_str(), "TQLLM", "tqllm", "Apache-2.0", "own"}; }
    size_t key_bytes(int64_t context, int kvheads, int head_dim) const override {
        const size_t blk = size_t(std::max(1, head_dim)) / 32;
        return size_t(context) * size_t(kvheads) * blk * (k_kind_ == tqllm_cuda::QsaKvKind::Q8 ? 34 : 18);
    }
    size_t value_bytes(int64_t context, int kvheads, int head_dim) const override {
        const size_t blk = size_t(std::max(1, head_dim)) / 32;
        return size_t(context) * size_t(kvheads) * blk * (v_kind_ == tqllm_cuda::QsaKvKind::Q8 ? 34 : 18);
    }
    void write_and_attend(const KvStep &) const override {
        throw std::runtime_error("KV format " + name_ + " is for QSA selected attention only");
    }
    bool selected_ok() const override { return true; }
    void attend_selected(const KvSelected & a) const override {
        tqllm_cuda::QsaDeviceSelection sel{a.positions, a.valid, a.width};
        tqllm_cuda::qsa_attention_selected_fmt(a.query, a.keys, a.values, sel, a.scores, a.inv, a.output,
                                               a.tokens, a.first_cells, a.heads, a.kvheads, a.head_dim,
                                               k_kind_, v_kind_, a.stream, a.kernel_tokens());
    }
};

void register_kv_dense() {
    register_kv_format("bf16", std::make_unique<KvBf16>());
    register_kv_format("qsa-q8", std::make_unique<KvQsaQuant>(
        "qsa-q8", "Unrotated per-32 Q8 (272 B/head) for QSA selected attention",
        tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8));
    register_kv_format("qsa-q8q4", std::make_unique<KvQsaQuant>(
        "qsa-q8q4", "Unrotated per-32 Q8 K (272 B) + Q4 V (144 B) for QSA selected attention",
        tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4));
}
}  // namespace tqllm::formats
