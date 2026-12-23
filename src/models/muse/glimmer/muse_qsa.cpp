// Muse adapter of the shared QSA component and the #324 study (muse_qsa.hpp).
#include "muse_engine.hpp"

#include "debug.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace tqllm {

MuseQsaStudy & muse_qsa_study() {
    static MuseQsaStudy s;
    return s;
}

namespace muse_detail {
namespace {
constexpr int kRatio = 4, kHeads = 4, kDim = 128, kRope = 64, kRows = 256;  // kRows: query rows attended per launch
constexpr float kTheta = 1e7f;
}  // namespace

struct MuseQsa {
    struct Layer {
        Buf w;                // FP16 [512 + 128][hidden]: query rows, then the key's
        Buf q_norm, k_norm;
        std::unique_ptr<tqllm_cuda::QsaIndexer> index;
    };
    std::map<uint32_t, Layer> layer;
    std::map<int, std::unique_ptr<tqllm_cuda::QsaBatchScratch>> scratch;  // by budget
    Buf xn, xh, qraw, kraw, qf, att, part, scores, inv, pos, valid;
    int width = 0;  // that scores / pos / valid hold
};

void MuseQsaDelete::operator()(MuseQsa * q) const { delete q; }

void MuseEngine::qsa_open(const std::string & path) {
    if (devs_.size() != 1 || tp_mode_ || slots_ != 1 || drafter_ || k_bits_ != 16 || v_bits_ != 16 || hp.n_embd_head_k != 128)
        throw std::runtime_error("muse_qsa study: needs one GPU, one slot, BF16 K/V and no drafter");
    const GgufFile f = gguf_open(path);
    qsa_.reset(new MuseQsa);
    MuseQsa & Q = *qsa_;
    DevCtx & D = cur();
    const size_t H = hp.n_embd, QD = hp.q_dim();
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        if (hp.is_swa(l)) continue;
        const std::string p = "blk." + std::to_string(l) + ".indexer.";
        MuseQsa::Layer L;
        L.w = Buf((kHeads + 1) * kDim * H * 2);
        size_t row = 0;
        for (const auto & [name, rows] : {std::pair<const char *, size_t>{"q_proj.weight", size_t(kHeads * kDim)}, {"k_proj.weight", size_t(kDim)}}) {
            const auto & t = f.tensors.at(p + name);
            if (t.type != GGML_BF16 || t.ne != std::vector<uint64_t>{H, rows})
                throw std::runtime_error("muse_qsa study: " + p + name + " is not BF16 [" + std::to_string(rows) + ", hidden]");
            const std::vector<char> raw = f.read(t);
            Buf b(raw.size());
            ck(cudaMemcpy(b.p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
            mk::bf16_to_f16(b.as<bf16>(), L.w.as<__half>() + row * H, rows * H, D.stream);
            ck(cudaStreamSynchronize(D.stream));
            row += rows;
        }
        L.q_norm = upload_norm(f, p + "q_norm.weight");
        L.k_norm = upload_norm(f, p + "k_norm.weight");
        L.index = std::make_unique<tqllm_cuda::QsaIndexer>(int(context_), kRatio, 2048, kHeads, kDim, kRope, kTheta, hp.f_norm_rms_eps);
        Q.layer.emplace(l, std::move(L));
    }
    const size_t R = size_t(rows_), NH = hp.n_head;
    Q.xn = Buf(R * H * 2), Q.xh = Buf(R * H * 2);
    Q.qraw = Buf(R * kHeads * kDim * 4), Q.kraw = Buf(R * kDim * 4);
    Q.qf = Buf(kRows * QD * 4), Q.att = Buf(kRows * QD * 4), Q.inv = Buf(kRows * NH * 4);
    // attention_hd128_merge_gate reads one split per head: {0, 1, -, -, the 128 values}
    Q.part = Buf(kRows * NH * mk::kAttnDecodeSplitStride * 4);
    std::vector<float> h(kRows * NH * size_t(mk::kAttnDecodeSplitStride), 0.f);
    for (size_t i = 0; i < kRows * NH; ++i) h[i * size_t(mk::kAttnDecodeSplitStride) + 1] = 1.f;
    ck(cudaMemcpy(Q.part.p, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    std::fprintf(stderr, "[muse] QSA study: %zu indexers from %s (debug, graphs off)\n", Q.layer.size(), path.c_str());
}

// Before the layer writes K/V: the block keys of rows [pos, pos + n), and their queries. x: the layer's input residual.
void MuseEngine::qsa_index(uint32_t l, const bf16 * x, int n, uint32_t pos) {
    MuseQsa & Q = *qsa_;
    auto & L = Q.layer.at(l);
    DevCtx & D = cur();
    const int H = int(hp.n_embd);
    if (L.index->size() > int(pos)) L.index->truncate(int(pos));
    if (L.index->size() != int(pos)) throw std::runtime_error("muse_qsa study: a gap in the indexer keys");
    mk::rms_centered_prep(x, layer_[l].attn_norm.as<float>(), Q.xn.p, n, H, hp.f_norm_rms_eps,
                          hp.centered_norms_folded ? 0.0f : 1.0f, mk::PrepOut::Bf16, D.stream);
    mk::bf16_to_f16(Q.xn.as<bf16>(), Q.xh.as<__half>(), size_t(n) * size_t(H), D.stream);
    const float one = 1.f, zero = 0.f;
    auto project = [&](size_t row, int rows, float * out) {
        cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, H, &one, L.w.as<__half>() + row * size_t(H), CUDA_R_16F, H,
                        Q.xh.p, CUDA_R_16F, H, &zero, out, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    project(0, kHeads * kDim, Q.qraw.as<float>());
    project(kHeads * kDim, kDim, Q.kraw.as<float>());
    L.index->append(Q.kraw.as<float>(), n, L.k_norm.as<float>(), D.stream);
}

// Attention over the study's picks into `out` (gated, in `mode` for o_proj); false: this block stays dense.
bool MuseEngine::qsa_attend(uint32_t l, const bf16 * q, const bf16 * gate, size_t gate_stride, void * out, int n, uint32_t pos,
                            mk::PrepOut mode) {
    MuseQsaStudy & S = muse_qsa_study();
    MuseQsa & Q = *qsa_;
    if (S.pick == MuseQsaPick::Dense) {
        qsa_record_mass(l, q, n, pos);
        return false;
    }
    if (int(pos) + n <= S.budget) return false;
    if (int(pos) < S.budget) throw std::runtime_error("muse_qsa study: a block crosses the budget");
    auto & L = Q.layer.at(l);
    DevCtx & D = cur();
    const int QD = int(hp.q_dim()), NH = int(hp.n_head), NKV = int(hp.n_head_kv);
    const int width = S.budget + kRatio - 1;
    if (Q.width < width) {
        ck(cudaStreamSynchronize(D.stream));
        Q.scores = Buf(size_t(kRows) * size_t(NH) * size_t(width) * 4);
        Q.pos = Buf(size_t(kRows) * size_t(width) * 4), Q.valid = Buf(size_t(kRows) * size_t(width));
        ck(cudaMemset(Q.valid.p, 1, Q.valid.n));
        Q.width = width;
    }
    for (int at = 0; at < n; at += kRows) {
        const int m = std::min(kRows, n - at), first = int(pos) + at;
        tqllm_cuda::QsaDeviceSelection sel{Q.pos.as<int32_t>(), Q.valid.as<uint8_t>(), width};
        if (S.pick == MuseQsaPick::Indexer) {
            sel = L.index->select_batch(Q.qraw.as<float>() + size_t(at) * kHeads * kDim, L.q_norm.as<float>(), first, m,
                                        qsa_scratch(S.budget), D.stream);
        } else {
            std::vector<int32_t> h(size_t(m) * size_t(width));
            for (int i = 0; i < m; ++i)
                muse_qsa_baseline(first + i, std::min(width, first + i + 1), S.pick == MuseQsaPick::HeadRecent, h.data() + size_t(i) * size_t(width));
            ck(cudaMemcpyAsync(Q.pos.p, h.data(), h.size() * 4, cudaMemcpyHostToDevice, D.stream));
            ck(cudaStreamSynchronize(D.stream));
        }
        mk::bf16_to_f32(q + size_t(at) * size_t(QD), Q.qf.as<float>(), size_t(m) * size_t(QD), D.stream);
        tqllm_cuda::qsa_attention_grouped(Q.qf.as<float>(), sl().kc[l].as<bf16>(), sl().vc[l].as<bf16>(), sel, Q.scores.as<float>(),
                                          Q.inv.as<float>(), Q.att.as<float>(), m, first + 1, NH, NKV, 128, D.stream);
        ck(cudaMemcpy2DAsync(Q.part.as<float>() + 4, size_t(mk::kAttnDecodeSplitStride) * 4, Q.att.p, 128 * 4, 128 * 4,
                             size_t(m) * size_t(NH), cudaMemcpyDeviceToDevice, D.stream));
        mk::attention_hd128_merge_gate(Q.part.as<float>(), gate + size_t(at) * gate_stride, gate_stride,
                                       static_cast<bf16 *>(out) + size_t(at) * size_t(QD), m, NH, 1, mode, D.stream);
    }
    return true;
}

tqllm_cuda::QsaBatchScratch & MuseEngine::qsa_scratch(int budget) {
    auto & s = qsa_->scratch[budget];
    if (!s) s = std::make_unique<tqllm_cuda::QsaBatchScratch>(kRows, int(context_), kRatio, budget);
    return *s;
}

// The dense attention of the requested rows, summed on the host over what each pick keeps.
void MuseEngine::qsa_record_mass(uint32_t l, const bf16 * q, int n, uint32_t pos) {
    MuseQsaStudy & S = muse_qsa_study();
    MuseQsa & Q = *qsa_;
    DevCtx & D = cur();
    const int NH = int(hp.n_head), NKV = int(hp.n_head_kv), G = NH / NKV;
    for (auto it = S.mass_pos.lower_bound(pos); it != S.mass_pos.end() && *it < pos + uint32_t(n); ++it) {
        const int row = int(*it - pos), cells = int(*it) + 1;
        Buf dots(size_t(cells) * size_t(NH) * 4);
        const float one = hp.attn_scale(), zero = 0.f;
        for (int g = 0; g < NKV; ++g)
            cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, cells, G, 128, &one, sl().kc[l].as<bf16>() + g * 128, CUDA_R_16BF, NKV * 128,
                            q + (size_t(row) * size_t(NH) + size_t(g * G)) * 128u, CUDA_R_16BF, 128, &zero,
                            dots.as<float>() + size_t(g * G) * size_t(cells), CUDA_R_32F, cells, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        std::vector<float> p(size_t(cells) * size_t(NH));
        ck(cudaMemcpyAsync(p.data(), dots.p, p.size() * 4, cudaMemcpyDeviceToHost, D.stream));
        ck(cudaStreamSynchronize(D.stream));
        for (int h = 0; h < NH; ++h) {
            float * r = p.data() + size_t(h) * size_t(cells);
            const float top = *std::max_element(r, r + cells);
            double sum = 0;
            for (int c = 0; c < cells; ++c) sum += (r[c] = std::exp(r[c] - top));
            for (int c = 0; c < cells; ++c) r[c] = float(r[c] / sum);
        }
        for (int budget : S.mass_budgets) {
            if (cells <= budget) continue;
            const auto sel = Q.layer.at(l).index->select_batch(Q.qraw.as<float>() + size_t(row) * kHeads * kDim, Q.layer.at(l).q_norm.as<float>(),
                                                               cells - 1, 1, qsa_scratch(budget), D.stream);
            std::vector<int32_t> hp_(size_t(sel.width));
            std::vector<uint8_t> hv(size_t(sel.width)), picked(size_t(cells), 0);
            ck(cudaStreamSynchronize(D.stream));
            ck(cudaMemcpy(hp_.data(), sel.positions, hp_.size() * 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(hv.data(), sel.valid, hv.size(), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hp_.size(); ++i)
                if (hv[i]) picked.at(size_t(hp_[i])) = 1;
            MuseQsaMass m = muse_qsa_shares(p, NH, cells, picked, budget, kRatio);
            m.layer = int(l), m.pos = cells - 1;
            S.mass.push_back(m);
        }
    }
}

}  // namespace muse_detail
}  // namespace tqllm
