#pragma once
// A hyper-connection mixer's quantised down and inject rows read one input: one matrix on the device, under the merged name
// (hc_*_down_inject), whether the file stores it merged or as two tensors (qwen4exp_stacks_mixer). A decode step projects it in
// one launch (mix_device, mix_device_qdi); the prefill's split names are row ranges of the same memory. Included by fn_checkpoint.hpp.
inline void Checkpoint::find_mixer_rows() {
    for (const auto & m : merged_) {
        if (!qwen4exp_mixer_pair(m) || !has_tensor(m.merged) || !has_tensor(m.a) || !has_tensor(m.b)) continue;
        if (&file(m.merged) != &file(m.a) || &file(m.merged) != &file(m.b)) continue;  // --mtp replaced one of them
        const auto & ts = file(m.merged).file().tensors;
        if (!qwen4exp_mixer_rows_type(ts.at(m.merged).type)) continue;
        mixer_rows_[m.a] = {m.merged, 0};
        mixer_rows_[m.b] = {m.merged, int(ts.at(m.a).ne[1])};
    }
}
inline bool Checkpoint::load_mixer_rows(Resident & slot, const std::string & name, int rows, int cols) const {
    const auto it = mixer_rows_.find(name);
    if (!resident || it == mixer_rows_.end()) return false;
    const auto & [whole, first] = it->second;
    const auto & t = file(whole).file().tensors.at(whole);
    require(t.ne[0] == uint64_t(cols) && uint64_t(first) + uint64_t(rows) <= t.ne[1], "mixer rows shape differs: " + name);
    auto & r = resident_[whole]; if (!r) r = std::make_unique<Resident>();
    load_native(*r, whole, int(t.ne[1]), cols);
    slot.m = r->m.fmt->row_range(r->m, first, rows);
    return true;
}
// the file itself stores the merged rows (UD-IQ4_XS), not the engine's stack of two tensors; prefix "blk.N.hc_attn_" / "blk.N.hc_ffn_"
inline bool Checkpoint::mixer_in_file(const std::string & prefix) const {
    const std::string whole = prefix + "down_inject.weight";
    if (!has_tensor(whole) || !file(whole).file().tensors.at(whole).parts.empty()) return false;
    for (const char * part : {"down.weight", "inject.weight"})
        if (has_tensor(prefix + part) && &file(prefix + part) != &file(whole)) return false;  // --mtp brought its own pair: the merged rows are the trunk's
    return true;
}
// Down and inject of two tensors may run in one launch of the ordinary projection with the bits of the two: every row keeps its own
// sums, whatever stands beside it (mixer_rows_join: not in a dense GEMM, nor for one row of Q8_0 below sm_120).
inline bool Checkpoint::joins_exact(const std::string & prefix, int tokens) const {
    const std::string whole = prefix + "down_inject.weight";
    if (!mixer_rows_.count(prefix + "down.weight") || !takes_half_input(whole) || !takes_half_input(prefix + "up.weight") ||
        f32_q6_projection || dense_int8_mode()) return false;
    const bool one_row_apart = file(whole).file().tensors.at(whole).type == GGML_Q8_0 && tqllm::has_mma_m16n8() && tqllm::device_caps().cc < 120;
    return tqllm::mixer_rows_join(tokens, run.tune.dense_min, one_row_apart);
}
// Fused down_inject Q8_0 matvec + split to FP16 lowh [n][lr] and F32 inject [n][streams] (decode and verify blocks).
inline bool Checkpoint::project_i8h_split(const std::string & name, const __half * xp, __half * lowh, float * inject,
                                                  int cols, int lr, int streams, int tokens) const {
    if (!resident || exact_f32() || cpu_q8_projection || tokens < 1 || (tokens > 64 && rt.block_seqs <= 1) || cols % 64) return false;
    const bool use_mma = tqllm::flashnext::i8h_use_mma(
        run.exact, tqllm::has_mma_m16n8() && cols >= 2048 && (lr + streams) <= 1024, (lr + streams) > 512, tokens, 32);
    const auto & t = file(name).file().tensors.at(name);
    if (t.type != GGML_Q8_0 || t.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(lr + streams)}) return false;
    auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>();
    load_native(*r, name, lr + streams, cols);
    if (batch_fp8_active(tokens) && !stream_ && !f32_q6_projection && (cols % 32) == 0 &&
        tqllm_cuda::Fp8Gemm::mxfp8_supported() && ensure_fp8()) {
        const int rows = lr + streams, ld = (rows + 15) & ~15;
        const void * key = tqllm::device_free_bytes() > (size_t(1024) << 20) ? static_cast<const char *>(r->m.p) + 1 : nullptr;  // project_stacked_h's key (same rows)
        const __half * whp = nullptr;
        if (!key || !fp8_->cached(key)) {
            const size_t need = size_t(ld) * cols;
            if (!fp8_tmp_ || fp8_tmp_->count < need) { PersistentAlloc keep; fp8_tmp_ = std::make_unique<Device<__half>>(need); }
            r->m.fmt->dequant_h(r->m, fp8_tmp_->p, nullptr);
            if (ld > rows) ck(cudaMemsetAsync(fp8_tmp_->p + size_t(rows) * cols, 0, size_t(ld - rows) * cols * sizeof(__half), nullptr));
            whp = fp8_tmp_->p;
        }
        if (!(half_src_ && fp8_x_ptr_ == xp && fp8_x_tok_ == tokens && fp8_x_k_ == cols)) {
            fp8_->quant_x(xp, cols, tokens, cols, nullptr);
            if (half_src_) { fp8_x_ptr_ = xp; fp8_x_tok_ = tokens; fp8_x_k_ = cols; }
        }
        Device<float> tmp_y(size_t(tokens) * ld);
        fp8_->gemm_f32(key, whp, ld, cols, tokens, tmp_y.p, ld, nullptr);
        tqllm_cuda::hc_low_split_h(tmp_y.p, ld, lr, streams, lowh, inject, tokens, nullptr);
        return true;
    }
    const auto kern = tqllm::flashnext::i8h_kernel(use_mma, tqllm::has_mma_m16n8(), tokens, cols);
    if (kern == tqllm::flashnext::I8hKernel::Mma)
        tqllm_cuda::i8h_mma_split_k4(static_cast<const int8_t *>(r->m.p), static_cast<const __half *>(r->m.aux),
                                     xp, lowh, inject, lr, streams, cols, tokens, stream_);
    else if (kern == tqllm::flashnext::I8hKernel::Volta)
        tqllm_cuda::volta::kq_i8h_split(static_cast<const int8_t *>(r->m.p), static_cast<const __half *>(r->m.aux),
                                        xp, lowh, inject, lr, streams, cols, tokens, stream_);
    else
        tqllm_cuda::i8h_matvec_fast_split(static_cast<const int8_t *>(r->m.p), static_cast<const __half *>(r->m.aux),
                                          xp, lowh, inject, lr, streams, cols, tokens, stream_);
    return true;
}
// Fused Q6_K hc_*_up (4*h x 256) + mix. rs set: x is the residual, normalized in the launch from its row scales, one sum per value
// (files that store the merged rows). rs null: x is the normalized rows, and the bits are those of the separate up projection + hc_mix.
inline bool Checkpoint::project_hc_up_mix(const std::string & name, const __half * lowh, const float * x, const float * rs, const float * rs_gamma,
                                             float * mixed, __half * mixed_h, int h, int streams, int lr, int tokens) const {
    if (!resident || exact_f32() || cpu_q8_projection || f32_q6_projection || streams != 4 || lr != 256 || tokens < 1 ||
        (tokens > 64 && rt.block_seqs <= 1) || batch_fp8_active(tokens) || (!rs && !tqllm::has_mma_m16n8()))
        return false;
    const auto & t = file(name).file().tensors.at(name);
    const bool q8 = t.type == GGML_Q8_0;
    if ((t.type != GGML_Q6_K && !q8) || t.ne != std::vector<uint64_t>{256u, uint64_t(4 * h)}) return false;
    if (q8 && (!tqllm::has_mma_m16n8() || !tqllm::mixer_rows_join(tokens, run.tune.dense_min, tqllm::device_caps().cc < 120))) return false;
    auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>();
    load_native(*r, name, 4 * h, 256);
    if (q8) {
        if (!r->m.fmt || std::string_view(r->m.fmt->name()) != "I8H") return false;
        tqllm_cuda::i8h_mma_hc_up_mix(static_cast<const int8_t *>(r->m.p), static_cast<const __half *>(r->m.aux), lowh, x, rs, rs_gamma, mixed, mixed_h, h, tokens, stream_);
        return true;
    }
    if (tqllm::has_mma_m16n8()) {
        const bool tiled = r->m.fmt && std::string_view(r->m.fmt->name()) == "K6T";
        const auto * w = static_cast<const uint8_t *>(r->m.p), * rec = static_cast<const uint8_t *>(r->m.aux);
        if (rs) tqllm_cuda::k6_mma_hc_up_mix_rs(w, rec, tiled, lowh, x, rs, rs_gamma, mixed, mixed_h, h, tokens, stream_);
        else tqllm_cuda::k6_mma_hc_up_mix(w, rec, tiled, lowh, x, mixed, mixed_h, h, tokens, stream_);
        return true;
    }
    return tqllm_cuda::volta::kq_k6_hc_up_mix_rs(static_cast<const uint8_t *>(r->m.p), r->m.aux,
                                                 lowh, x, rs, rs_gamma, mixed, mixed_h, h, tokens, stream_);
}
