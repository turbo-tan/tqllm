// Muse adapter of the shared QSA component (muse_qsa.hpp).
#include "muse_engine.hpp"

#include "debug.hpp"
#include "gguf.hpp"
#include "qsa_select.cuh"

#include <cstdio>
#include <map>
#include <vector>

namespace tqllm {

MuseQsaRule & muse_qsa_override() {
    static MuseQsaRule r{-1, 4092};
    return r;
}

namespace muse_detail {
namespace {
constexpr int kRatio = MuseQsaRule::kRatio, kHeads = 4, kDim = 128, kRope = 64;
constexpr float kTheta = 1e7f;
}  // namespace

struct MuseQsa {
    struct Layer {
        Buf w;  // FP16 [512 + 128][hidden]: query rows, then the key's
        Buf q_norm, k_norm;
        Buf node_keys;  // raw keys of the last draft tree's nodes [kMaxVerifyN][128], not in the index before qsa_accept
        std::unique_ptr<tqllm_cuda::QsaIndexer> index;
    };
    MuseQsaRule rule;
    std::map<uint32_t, Layer> layer;
    Buf xh, qraw, kraw;  // the layer input after its norm, FP16; projections
    // for `budget` (0: not made yet): selection scratch, the picked rows of each plane [kMaxVerifyN][width], the row's
    // position in the compact copy
    int budget = 0;
    std::unique_ptr<tqllm_cuda::QsaBatchScratch> scratch;
    Buf k, v, ks, vs, last;
    int tree_rows = 0;  // nodes in node_keys that wait for qsa_accept
};

void MuseQsaDelete::operator()(MuseQsa * q) const { delete q; }

void qsa_load_f16(const std::vector<char> & rows, __half * out, cudaStream_t stream) {
    Buf b(rows.size());
    // on the stream of the convert: a plain cudaMemcpy may return before its last chunk is on the card
    ck(cudaMemcpyAsync(b.p, rows.data(), rows.size(), cudaMemcpyHostToDevice, stream));
    mk::bf16_to_f16(b.as<bf16>(), out, rows.size() / 2, stream);
    ck(cudaStreamSynchronize(stream));
}

void MuseEngine::qsa_open(const GgufFile & model, int from) {
    const char * why = devs_.size() != 1 || tp_mode_ ? "it runs on one GPU" : slots_ != 1 ? "it needs --np 1"
                     : hp.n_embd_head_k != 128 || hp.n_embd % 256 != 0 ? "the model's sizes are not supported" : nullptr;
    if (why) {
        std::fprintf(stderr, "[muse] WARN: --qsa-from is ignored, attention stays dense: %s\n", why);
        return;
    }
    const char * side = debug_cstr("muse_qsa");
    const GgufFile other = side && *side ? gguf_open(side) : GgufFile{};
    const GgufFile & f = side && *side ? other : model;
    auto Q = std::unique_ptr<MuseQsa, MuseQsaDelete>(new MuseQsa);
    DevCtx & D = cur();
    const size_t H = hp.n_embd, R = size_t(rows_);
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        if (hp.is_swa(l)) continue;
        const std::string p = "blk." + std::to_string(l) + ".indexer.";
        if (!f.tensors.count(p + "q_proj.weight")) {
            std::fprintf(stderr, "[muse] WARN: --qsa-from is set, but the model file has no QSA indexer for layer %u: attention stays dense\n", l);
            return;
        }
        MuseQsa::Layer L;
        L.w = Buf((kHeads + 1) * kDim * H * 2);
        size_t row = 0;
        for (const auto & [name, rows] : {std::pair<const char *, size_t>{"q_proj.weight", size_t(kHeads * kDim)}, {"k_proj.weight", size_t(kDim)}}) {
            const auto & t = f.tensors.at(p + name);
            if (t.type != GGML_BF16 || t.ne != std::vector<uint64_t>{H, rows})
                throw std::runtime_error("muse: " + p + name + " is not BF16 [" + std::to_string(rows) + ", hidden]");
            qsa_load_f16(f.read(t), L.w.as<__half>() + row * H, D.stream);
            row += rows;
        }
        L.q_norm = upload_norm(f, p + "q_norm.weight");
        L.k_norm = upload_norm(f, p + "k_norm.weight");
        L.index = std::make_unique<tqllm_cuda::QsaIndexer>(int(context_), kRatio, 2048, kHeads, kDim, kRope, kTheta, hp.f_norm_rms_eps);
        L.node_keys = Buf(size_t(kMaxVerifyN) * kDim * 4);
        // Decode graphs keep these addresses, so the key rings and the RoPE table get their final size now.
        L.index->reserve_dpos(rows_, D.stream);
        Q->layer.emplace(l, std::move(L));
    }
    if (Q->layer.empty()) return;
    Q->layer.begin()->second.index->prepare_rope(int(context_) + rows_ + 512, D.stream);
    Q->xh = Buf(R * H * 2);
    Q->qraw = Buf(size_t(kMaxVerifyN) * kHeads * kDim * 4), Q->kraw = Buf(R * kDim * 4);
    Q->rule.from = from;
    if (const char * b = debug_cstr("muse_qsa_budget"); b && *b) Q->rule.budget = std::stoi(b);
    qsa_ = std::move(Q);
    qsa_buffers(qsa_->rule.budget);
    std::fprintf(stderr, "[muse] QSA: decode reads %d picked positions once it sees %d keys (approximate; the prompt is read dense)\n",
                 qsa_->rule.budget, qsa_->rule.first_sparse());
}

// Buffers of the sparse rows for a budget; a captured graph holds them, so the budget is the graph epoch.
void MuseEngine::qsa_buffers(int budget) {
    MuseQsa & Q = *qsa_;
    if (Q.budget == budget) return;
    if (budget < 64 || budget % kRatio || budget > 8188 || uint32_t(budget) + kRatio > context_)
        throw std::invalid_argument("muse: the QSA budget must be a multiple of 4 from 64 to 8188 and fit the context");
    synchronize();
    cur().graph_runner.clear();
    const size_t rows = size_t(kMaxVerifyN) * size_t(budget + kRatio - 1);
    const auto kb = qsa_row_bytes(k_bits_), vb = qsa_row_bytes(v_bits_);
    Q.budget = 0;
    Q.scratch.reset();
    Q.k = Buf{}, Q.v = Buf{}, Q.ks = Buf{}, Q.vs = Buf{};
    Q.scratch = std::make_unique<tqllm_cuda::QsaBatchScratch>(kMaxVerifyN, int(context_), kRatio, budget);
    Q.k = Buf(rows * kb.first), Q.ks = Buf(rows * kb.second);
    Q.v = Buf(rows * vb.first), Q.vs = Buf(rows * vb.second);
    const int last = budget + kRatio - 2;
    if (!Q.last.p) Q.last = Buf(sizeof(int));
    ck(cudaMemcpy(Q.last.p, &last, sizeof last, cudaMemcpyHostToDevice));
    Q.budget = budget;
}

// bytes per position of a K or V plane of a global layer, and of its scales (allocate())
std::pair<size_t, size_t> MuseEngine::qsa_row_bytes(int bits) const {
    const size_t kv = hp.n_head_kv;
    return bits == 16 ? std::pair<size_t, size_t>{kv * 256u, 0u} : std::pair<size_t, size_t>{kv * (bits == 8 ? 128u : 64u), kv * 8u};
}

// Before a step's graph or launches: the indexers hold exactly the keys below pos; returns the step's sparse rows (a bit each).
uint32_t MuseEngine::qsa_begin(uint32_t pos, int n) {
    MuseQsa & Q = *qsa_;
    for (auto & [l, L] : Q.layer) {
        if (L.index->size() < int(pos)) throw std::runtime_error("muse: positions without QSA keys");
        if (L.index->size() > int(pos)) L.index->truncate(int(pos));
    }
    const MuseQsaRule & o = muse_qsa_override();
    const MuseQsaRule & rule = o.from >= 0 ? o : Q.rule;
    qsa_sparse_ = rule.sparse_rows(int(pos), n, qsa_prompt_ || n > kMaxVerifyN, tree_verify_ ? h_tree_dep_ : nullptr);
    if (qsa_sparse_) qsa_buffers(rule.budget);
    Q.tree_rows = 0;
    return qsa_sparse_;
}

// After it: a replayed graph appended the keys on the device only.
void MuseEngine::qsa_end(uint32_t pos, int n) {
    if (tree_verify_) {
        qsa_->tree_rows = n;
        return;
    }
    for (auto & [l, L] : qsa_->layer) {
        const int end = int(pos) + n, have = L.index->size();
        if (have > end) L.index->truncate(end);
        else if (have < end) L.index->advance_dpos(end - have);
    }
}

// The accepted nodes of the last tree become the keys at its position on. path: their m rows on the device (null: 0 .. m - 1).
void MuseEngine::qsa_accept(const int * path, int m) {
    MuseQsa & Q = *qsa_;
    if (!Q.tree_rows) return;  // a chain: qsa_index appended its keys
    if (m < 1 || m > Q.tree_rows) throw std::invalid_argument("muse: accepted nodes outside the draft tree");
    DevCtx & D = cur();
    for (auto & [l, L] : Q.layer) {
        const float * keys = L.node_keys.as<float>();
        if (path) {
            tqllm_cuda::qsa_gather_rows(keys, path, m, kDim * 4, Q.kraw.p, D.stream);
            keys = Q.kraw.as<float>();
        }
        L.index->append_dpos(keys, m, L.k_norm.as<float>(), D.dpos.as<int>(), int(context_), D.stream);
    }
    Q.tree_rows = 0;
}

uint64_t MuseEngine::qsa_epoch() const { return qsa_ ? uint64_t(qsa_->budget) : 0u; }

// The indexer's block keys of rows [pos, pos + n), and for decode rows their queries. x: the layer's input residual.
void MuseEngine::qsa_index(uint32_t l, const bf16 * x, int n) {
    MuseQsa & Q = *qsa_;
    auto & L = Q.layer.at(l);
    DevCtx & D = cur();
    const int H = int(hp.n_embd);
    mk::rms_centered_prep(x, layer_[l].attn_norm.as<float>(), Q.xh.p, n, H, hp.f_norm_rms_eps,
                          hp.centered_norms_folded ? 0.0f : 1.0f, mk::PrepOut::F16Plain, D.stream);
    if (n > kMaxVerifyN) {
        const float one = 1.f, zero = 0.f;
        cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, kDim, n, H, &one, L.w.as<__half>() + size_t(kHeads * kDim) * size_t(H), CUDA_R_16F, H,
                        Q.xh.p, CUDA_R_16F, H, &zero, Q.kraw.p, CUDA_R_32F, kDim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        L.index->append(Q.kraw.as<float>(), n, L.k_norm.as<float>(), D.stream);
        return;
    }
    float * keys = (tree_verify_ ? L.node_keys : Q.kraw).as<float>();
    tqllm_cuda::qsa_project(Q.xh.as<__half>(), L.w.as<__half>(), keys, kHeads * kDim, kDim, n, H, D.stream);
    if (!tree_verify_) L.index->append_dpos(keys, n, L.k_norm.as<float>(), D.dpos.as<int>(), int(context_), D.stream);
    if (qsa_sparse_)
        tqllm_cuda::qsa_project(Q.xh.as<__half>(), L.w.as<__half>(), Q.qraw.as<float>(), 0, kHeads * kDim, n, H, D.stream);
}

// Attention of the sparse rows of n into `out` (gated, in `mode` for o_proj).
void MuseEngine::qsa_attend(uint32_t l, const bf16 * q, const bf16 * gate, size_t gate_stride, void * out, int n, mk::PrepOut mode) {
    MuseQsa & Q = *qsa_;
    auto & L = Q.layer.at(l);
    DevCtx & D = cur();
    const SlotState & st = sl();
    const size_t QD = hp.q_dim();
    const auto kb = qsa_row_bytes(k_bits_), vb = qsa_row_bytes(v_bits_);
    const int * dpos = D.dpos.as<int>(), * dep = D.d_tree_dep.as<int>(), max_pos = int(context_) - n;
    const tqllm_cuda::QsaDeviceSelection sel = tree_verify_
        ? L.index->select_batch_tree_dpos(Q.qraw.as<float>(), L.q_norm.as<float>(), L.node_keys.as<float>(), dpos, dep, dep + kMaxVerifyN,
                                          L.k_norm.as<float>(), max_pos, n, *Q.scratch, D.stream)
        : L.index->select_batch_dpos(Q.qraw.as<float>(), L.q_norm.as<float>(), dpos, max_pos, n, *Q.scratch, D.stream);
    const size_t W = size_t(sel.width);
    // A dense row's picks do not fill the width, so only runs of sparse rows are copied (a tree across the threshold has several).
    for (int first = 0, end; first < n; first = end) {
        const uint32_t kind = qsa_sparse_ >> first & 1u;
        for (end = first + 1; end < n && (qsa_sparse_ >> end & 1u) == kind;) ++end;
        if (!kind) continue;
        const int32_t * picks = sel.positions + size_t(first) * W;
        const int count = (end - first) * int(W);
        const size_t to = size_t(first) * W;
        tqllm_cuda::qsa_gather_rows(st.kc[l].p, picks, count, int(kb.first), Q.k.as<char>() + to * kb.first, D.stream);
        tqllm_cuda::qsa_gather_rows(st.vc[l].p, picks, count, int(vb.first), Q.v.as<char>() + to * vb.first, D.stream);
        if (kb.second) tqllm_cuda::qsa_gather_rows(st.kc_s[l].p, picks, count, int(kb.second), Q.ks.as<char>() + to * kb.second, D.stream);
        if (vb.second) tqllm_cuda::qsa_gather_rows(st.vc_s[l].p, picks, count, int(vb.second), Q.vs.as<char>() + to * vb.second, D.stream);
    }
    for (size_t r = 0; r < size_t(n); ++r) {  // each row has its own picks: one query over W rows
        if (!(qsa_sparse_ >> r & 1u)) continue;
        const size_t at = r * W;
        mk::attention_hd128_gated_quant(q + r * QD, Q.k.as<char>() + at * kb.first, Q.v.as<char>() + at * vb.first,
                                        reinterpret_cast<const __half *>(Q.ks.as<char>() + at * kb.second),
                                        reinterpret_cast<const __half *>(Q.vs.as<char>() + at * vb.second), k_bits_, v_bits_,
                                        gate + r * gate_stride, gate_stride, static_cast<bf16 *>(out) + r * QD, D.part.as<float>(),
                                        Q.last.as<int>(), 1, int(W), int(hp.n_head), int(hp.n_head_kv), hp.attn_scale(), mode, D.stream,
                                        nullptr, nullptr);
    }
}

}  // namespace muse_detail
}  // namespace tqllm
