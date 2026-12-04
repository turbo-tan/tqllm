#include "qwen35_engine.hpp"
#include "readout_lse.cuh"

namespace tqllm::qwen35_detail {

bool Qwen35Engine::set_readouts(const std::vector<uint32_t> & pos, const std::vector<std::vector<uint32_t>> & ids) {
    if (pos.size() != ids.size()) throw std::invalid_argument("readouts: one candidate list per position");
    ro_pos = pos;
    ro_ids = ids;
    ro_out.clear();
    ro_ready = false;
    return true;
}

bool Qwen35Engine::readout_logprobs(std::vector<std::vector<double>> & out) {
    if (!ro_ready) return false;
    out = std::move(ro_out);
    ro_out.clear();
    ro_ready = false;
    return true;
}

uint32_t Qwen35Engine::ro_begin(uint32_t P, bool head_ok) {
    ro_ready = false;
    ro_out.clear();
    if (ro_pos.empty()) return P;
    if (!head_ok || !lm_head.fmt)
        throw std::runtime_error("readouts: this model cannot return its logits (it needs a full-vocabulary LM head and no drafter or MTP)");
    const size_t R = ro_pos.size(), H = cfg.hidden;
    std::vector<uint32_t> flat;
    std::vector<int> off{0};
    uint32_t lo = P;
    for (size_t i = 0; i < R; ++i) {
        if (ro_pos[i] >= P) throw std::invalid_argument("readouts: position " + std::to_string(ro_pos[i]) + " is outside the prompt");
        lo = std::min(lo, ro_pos[i]);
        for (uint32_t id : ro_ids[i]) {
            if (id >= cfg.vocab) throw std::invalid_argument("readouts: token id " + std::to_string(id) + " is outside the vocabulary");
            flat.push_back(id);
        }
        off.push_back(int(flat.size()));
    }
    if (R > ro_hid_rows) {
        ro_hid = Buf(R * H * 2);
        ro_hid_rows = R;
    }
    if (!ro_norm.p) {
        ro_norm = Buf(size_t(kReadoutCols) * H * 2);
        ro_logits = Buf(size_t(kReadoutCols) * lm_head.rows * 4);
    }
    if (flat.size() + R + 1 > ro_idx_n) {
        ro_idx_n = flat.size() + R + 1;
        ro_idx = Buf(ro_idx_n * 4);
        ro_off = Buf(ro_idx_n * 4);
        ro_val = Buf(ro_idx_n * 8);
    }
    if (!flat.empty()) ck(cudaMemcpyAsync(ro_idx.p, flat.data(), flat.size() * 4, cudaMemcpyHostToDevice, stream));
    ck(cudaMemcpyAsync(ro_off.p, off.data(), off.size() * 4, cudaMemcpyHostToDevice, stream));
    sync_ck();  // the host vectors go out of scope
    return lo;
}

void Qwen35Engine::ro_gather(uint32_t t, int m) {
    const size_t H = cfg.hidden;
    for (size_t i = 0; i < ro_pos.size(); ++i)
        if (ro_pos[i] >= t && ro_pos[i] < t + uint32_t(m))
            ck(cudaMemcpyAsync(ro_hid.as<bf16>() + i * H, v_hid.as<bf16>() + size_t(ro_pos[i] - t) * H, H * 2,
                               cudaMemcpyDeviceToDevice, stream));
}

void Qwen35Engine::ro_finish() {
    if (ro_pos.empty()) return;
    const int H = int(cfg.hidden), R = int(ro_pos.size()), mc = lm_head.fmt->max_batch_cols();
    auto * NP = ro_norm.as<bf16>();
    // the same final norm and head kernels as the last prompt position of a one-token request (per-column results do
    // not depend on the column count up to max_batch_cols)
    for (int c0 = 0; c0 < R; c0 += kReadoutCols) {
        const int gc = std::min(kReadoutCols, R - c0);
        tqllm_cuda::rms_f(ro_hid.as<bf16>() + size_t(c0) * H, H, out_norm, NP, H, H, gc, cfg.eps, stream);
        for (int c1 = 0; c1 < gc; c1 += mc) {
            const int nc = std::min(mc, gc - c1);
            prep_input(lm_head.fmt->basis(), NP + size_t(c1) * H, v_xh.as<__half>(), H, nc);
            lm_head.fmt->matvec_f32(lm_head, v_xh.as<__half>(), ro_logits.as<float>() + size_t(c1) * lm_head.rows, nc, stream);
        }
        tqllm_cuda::readout_logprobs(ro_logits.as<float>(), lm_head.rows, int(cfg.vocab), gc, ro_idx.as<uint32_t>(),
                                     ro_off.as<int>() + c0, ro_val.as<double>(), stream);
    }
    size_t total = 0;
    for (const auto & v : ro_ids) total += v.size();
    std::vector<double> vals(total);
    if (total) ck(cudaMemcpyAsync(vals.data(), ro_val.p, total * 8, cudaMemcpyDeviceToHost, stream));
    sync_ck();
    ro_out.assign(size_t(R), {});
    for (size_t i = 0, k = 0; i < size_t(R); ++i)
        for (size_t j = 0; j < ro_ids[i].size(); ++j) ro_out[i].push_back(vals[k++]);
    ro_pos.clear();
    ro_ids.clear();
    ro_ready = true;
}

}  // namespace tqllm::qwen35_detail
