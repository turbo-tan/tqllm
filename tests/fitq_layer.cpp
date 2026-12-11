#include "fitq_reference.hpp"
#include "fn_model.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace {
using namespace fitq_reference;

std::vector<float> dense_cpu(const Checkpoint & cp, const std::string & name, std::span<const float> x,
                             int rows = 0, bool bf16_out = true) {
    const auto & file = cp.file(name);
    const auto & t = file.file().tensors.at(name);
    check(t.ne[0] == x.size(), name + ": input shape");
    const auto raw = file.tensor(name);
    if (!rows) rows = int(t.ne[1]);
    std::vector<float> result(rows);
    if (t.type == GGML_BF16 || t.type == GGML_F32) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0;
            for (size_t c = 0; c < x.size(); ++c) {
                const size_t i = r * x.size() + c;
                float w;
                if (t.type == GGML_BF16) {
                    uint16_t bits;
                    std::memcpy(&bits, raw.data + 2 * i, 2);
                    w = bf16(bits);
                } else {
                    std::memcpy(&w, raw.data + 4 * i, 4);
                }
                acc += double(w) * (t.type == GGML_BF16 ? bf16_round(x[c]) : x[c]);
            }
            result[r] = float(acc);
        }
    } else {
        Payload p(raw);
        static constexpr std::array<std::string_view, 8> kCodes = {
            "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8"};
        check(p.hdr.code < kCodes.size(), name + ": unknown FITQ code");
        fitq::Record r;
        r.kind = p.hdr.code == kFitqCodePlain8 ? "plain8" : "packed";
        r.code = std::string(kCodes[p.hdr.code]);
        r.shape = {p.hdr.rows, p.hdr.cols};
        const auto q = stored_rows(r, p.streams, 0, rows);
        const auto a = activate_cpu(x, 1 << p.hdr.rot_in_log2, p.signs);
        std::vector<uint8_t> signs(p.outputs.empty() ? 0 : p.hdr.rows);
        if (!signs.empty()) fitq::unpack_signs(p.outputs, signs);
        result = reference(p, q, a, rows, int(x.size()), signs);
        if (bf16_out) for (auto & y : result) y = bf16_round(y);
    }
    return result;
}

std::vector<float> dense_vector(const Checkpoint & cp, const std::string & name, size_t count) {
    const auto & f = cp.file(name);
    const auto raw = f.tensor(name);
    check(f.file().tensors.at(name).type == GGML_F32 && raw.size == count * sizeof(float), name + ": not an FP32 vector");
    std::vector<float> out(count);
    std::memcpy(out.data(), raw.data, raw.size);
    return out;
}

double dot(std::span<const float> a, std::span<const float> b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0, std::plus<>{},
                              [](float x, float y) { return double(x) * y; });
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

std::vector<float> layer0_residual(const Checkpoint & cp, std::span<const float> residual) {
    const int h = cp.config.hidden, streams = cp.config.hc, width = h * streams;
    const int kh = cp.key_heads, vh = cp.value_heads, d = cp.state_dim, channels = (2 * kh + vh) * d;
    const std::string prefix = "blk.0.";
    const auto gamma = dense_vector(cp, prefix + "hc_attn_norm.weight", width);
    std::vector<float> norm(width), mixed(h), gated(vh * d);
    // Keep the HC mixer's FP32 rounding points before BF16 and A8 conversion.
    // A single FP64 expression can put the corrected gamma on the other side
    // of a rounding boundary even when the projections themselves agree.
    for (int s = 0; s < streams; ++s) {
        const auto x = residual.subspan(s * h, h);
        const float inv = 1.f / std::sqrt(float(dot(x, x) / h) + float(cp.epsilon));
        for (int j = 0; j < h; ++j) norm[s * h + j] = (x[j] * inv) * gamma[s * h + j];
    }
    auto low = dense_cpu(cp, prefix + "hc_attn_down.weight", norm);
    for (auto & x : low) {
        const float v = x / streams;
        x = v / (1.f + std::exp(-v));
    }
    const auto read_gate = dense_cpu(cp, prefix + "hc_attn_up.weight", low);
    const auto inject = dense_cpu(cp, prefix + "hc_attn_inject.weight", norm);
    for (int j = 0; j < h; ++j) {
        float sum = 0;
        for (int s = 0; s < streams; ++s) {
            const int i = s * h + j;
            const float gate = 1.f / (1.f + std::exp(-read_gate[i]));
            sum += norm[i] * gate;
        }
        mixed[j] = sum / streams;
    }
    auto qkv = dense_cpu(cp, prefix + "attn_qkv.weight", mixed);
    const auto z = dense_cpu(cp, prefix + "attn_gate.weight", mixed);
    const auto beta = dense_cpu(cp, prefix + "ssm_beta.weight", mixed);
    const auto conv = dense_vector(cp, prefix + "ssm_conv1d.weight", size_t(channels) * cp.conv_kernel);
    const auto gdn_gamma = dense_vector(cp, prefix + "ssm_norm.weight", d);
    // At the first position, the convolution has only its last tap, and the old
    // delta state is zero: alpha/decay cancels out of the state update.
    for (int j = 0; j < channels; ++j) {
        const float v = qkv[j] * conv[(j + 1) * cp.conv_kernel - 1];
        qkv[j] = float(v * sigmoid(v));
    }
    for (int v = 0; v < vh; ++v) {
        // The source checkpoint groups adjacent value heads under each key head.
        const int group = v / (vh / kh);
        const auto q = std::span(qkv).subspan(group * d, d);
        const auto k = std::span(qkv).subspan((kh + group) * d, d);
        const double min_norm = cp.epsilon * cp.epsilon;
        const double scale = sigmoid(beta[v]) * dot(q, k) /
            std::sqrt(d * std::max(dot(q, q), min_norm) * std::max(dot(k, k), min_norm));
        const auto value = std::span(qkv).subspan((2 * kh + v) * d, d);
        const double inv = 1.0 / std::sqrt(scale * scale * dot(value, value) / d + cp.epsilon);
        for (int j = 0; j < d; ++j) gated[v * d + j] = float(value[j] * scale * inv * gdn_gamma[j] * sigmoid(z[v * d + j]));
    }
    const auto block = dense_cpu(cp, prefix + "ssm_out.weight", gated);
    std::vector<float> out(width);
    for (int s = 0; s < streams; ++s)
        for (int j = 0; j < h; ++j)
            out[s * h + j] = float(residual[s * h + j] + block[j] * (2 * sigmoid(inject[s] / streams)));
    return out;
}

void check_routed_layer(Checkpoint & cp, Fixtures & fixtures, const std::vector<float> & input) {
    cp.run.exact = true;
    const auto & c = cp.config;
    constexpr int layer = 0, tokens = 5;
    check(cp.a8_gate_input(layer).meta, "A8 shared gate signs were not preloaded");
    const auto source = [&](int l, int e) { return cp.expert_payload(l, e); };
    const size_t budget = size_t(1) << 30;
    MixedExpertCache full(c.layers, c.experts, c.hidden, c.expert_ff, c.experts, budget, source, nullptr);
    std::vector<int> all(c.experts);
    std::iota(all.begin(), all.end(), 0);
    full.prepare(layer, all);
    const auto layout = full.bank_layout(layer);
    const auto packed_size = layout.block * c.experts;
    char * packed = nullptr;
    ck(cudaMallocHost(&packed, packed_size));
    std::unique_ptr<char, decltype(&cudaFreeHost)> packed_owner(packed, cudaFreeHost);
    for (int e = 0; e < c.experts; ++e) {
        size_t off = size_t(e) * layout.block;
        const auto projections = tqllm::repack_expert(source(layer, e), c.hidden, c.expert_ff, false);
        for (const auto & projection : projections) {
            if (!projection.empty()) std::memcpy(packed + off, projection.data(), projection.size());
            off += projection.size();
        }
        check(off == size_t(e + 1) * layout.block, "FITQ staged expert block size");
    }
    MixedExpertCache stage(c.layers, c.experts, c.hidden, c.expert_ff, c.topk, budget, source, nullptr);
    stage.set_prepacked([&](int l, int e) { return l == layer ? packed + size_t(e) * layout.block : nullptr; }, true);
    stage.prepare(layer, {0});
    ck(cudaDeviceSynchronize());

    std::vector<float> prompt(tokens * input.size());
    for (int t = 0; t < tokens; ++t)
        std::rotate_copy(input.begin(), input.begin() + t, input.end(), prompt.begin() + t * input.size());
    auto decode_verify = [&](MixedExpertCache & cache, int n) {
        DecodeModel model(cp, fixtures, cache, 1024);
        model.spec = n > 1;
        auto residual = std::make_unique<::Device<float>>(size_t(n) * input.size());
        residual->put(std::vector<float>(prompt.begin(), prompt.begin() + residual->count));
        model.layer_forward_step(layer, residual, n, nullptr, nullptr, cache, nullptr, nullptr, true);
        return residual->get();
    };
    const auto decode = decode_verify(full, 1);
    check(decode == decode_verify(stage, 1), "FITQ resident and host-slot decode differ");
    const auto verify = decode_verify(full, tokens);
    check(verify == decode_verify(stage, tokens), "FITQ resident and wave verify differ");
    {
        DecodeModel model(cp, fixtures, stage, 1024);
        ::Device<float> wide(prompt.size());
        wide.put(prompt);
        model.prefill_layer(layer, wide.p, tokens, nullptr, stage);
        require_relative(wide.get(), verify, 1e-6, "FITQ staged layer vs resident verify");
        model.release_prefill();
    }
    std::puts("FITQ layer 0: resident and host-slot decode bit-exact; staged prefill matches resident verify");
}

void check_fitq_mtp(const char * dir, const std::vector<float> & input) {
    const auto vocab_path = std::filesystem::temp_directory_path() /
                            ("tqllm-fitq-draft-vocab-" + std::to_string(getpid()) + ".txt");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            unsetenv("TQFN_DRAFT_VOCAB");
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{vocab_path};

    // Exercise load_folder_mtp, MTP A8 gate-input preload, split eh_proj, sliced FITQ draft_head, and park/unpark.
    std::string source(dir);
    char * argv[] = {nullptr, nullptr, source.data()};
    Checkpoint cp(3, argv, /*load_folder_mtp=*/true);
    cp.resident = true;
    check(cp.has_mtp, "FITQ load_folder_mtp did not expose MTP block");
    cp.preload_a8_gate_inputs();
    const int L = cp.config.layers, h = cp.config.hidden, hc = cp.config.hc;
    const int V = cp.vocab_rows();
    check(V >= 64, "FITQ MTP test vocabulary too small");
    const std::vector<int> draft_ids{V - 1, 0, 17, 5, std::min(1024, V - 2), 3, std::min(40960, V - 3), 42, 9};
    {
        std::ofstream out(vocab_path);
        out << "llama-mtp-vocab-v1 " << V << " " << draft_ids.size() << "\n";
        for (int id : draft_ids) out << id << "\n";
    }
    setenv("TQFN_DRAFT_VOCAB", vocab_path.c_str(), 1);
    check(int(input.size()) >= h * hc, "FITQ MTP test input too short");
    check(cp.a8_gate_input(L).meta && cp.a8_gate_input(L).cols == h,
          "MTP layer shared gate signs were not preloaded");

    // Verify sliced FITQ plain8 draft_head (argmax_device, argmax_into, argmax_many) against full A8 head.
    constexpr int many = 3;
    std::vector<float> h_rows(size_t(many) * h);
    for (int t = 0; t < many; ++t)
        for (int i = 0; i < h; ++i)
            h_rows[size_t(t) * h + i] = input[size_t((i + t * 37) % int(input.size()))];
    ::Device<float> d_in(h_rows.size());
    d_in.put(h_rows);
    const auto full_logits = cp.head_logits_device(d_in.p, many);
    std::vector<int> expected_many(many);
    for (int t = 0; t < many; ++t) {
        int best_id = draft_ids[0];
        float best_val = full_logits[size_t(t) * V + draft_ids[0]];
        for (int id : draft_ids) {
            const float v = full_logits[size_t(t) * V + id];
            if (v > best_val) { best_val = v; best_id = id; }
        }
        expected_many[t] = best_id;
    }
    float conf_before = 0.f;
    const int got_draft = cp.draft_head_argmax_device(d_in.p, 1, &conf_before);
    check(got_draft == expected_many[0] && conf_before > 0.f && conf_before <= 1.f,
          "FITQ draft_head_argmax_device disagrees with full head");
    ::Device<__half> d_hin(h);
    ::Device<float> d_logits(draft_ids.size());
    ::Device<uint32_t> d_pack(2 + tqllm_cuda::kFnSoftmaxPeakScratch);
    cp.draft_head_argmax_into(d_in.p, 1, d_hin.p, d_logits.p, d_pack.p);
    const auto pack_host = d_pack.get();
    check(int(pack_host[0]) == expected_many[0], "FITQ draft_head_argmax_into dmap mismatch");
    const auto got_many = cp.draft_head_argmax_many(d_in.p, many);
    check(got_many == expected_many, "FITQ draft_head_argmax_many disagrees with full head");

    // Parking and unparking FITQ heads must repoint Mat::meta for both full and draft heads and bump bank_epoch.
    const int epoch_before = cp.rt.bank_epoch;
    check(cp.park_heads() > 0, "FITQ park_heads freed zero bytes");
    {
        ::Device<uint8_t> poison(size_t(64) << 20);
        ck(cudaMemset(poison.p, 0xa5, poison.count));
        cp.unpark_heads();
    }
    check(cp.rt.bank_epoch > epoch_before, "unpark_heads must bump bank_epoch");
    check(cp.head_logits_device(d_in.p, 1) == std::vector<float>(full_logits.begin(), full_logits.begin() + V),
          "FITQ full head logits changed after park/unpark");
    float conf_after = 0.f;
    const int draft_after = cp.draft_head_argmax_device(d_in.p, 1, &conf_after);
    check(draft_after == expected_many[0] && conf_after == conf_before,
          "FITQ draft_head_argmax_device changed after park/unpark");

    // Verify split MTP eh_proj_embd + eh_proj_hidden + fn_add_broadcast_f32 against CPU reference.
    const std::string nx = "blk." + std::to_string(L) + ".nextn.";
    check(!cp.has_tensor(nx + "eh_proj.weight") &&
          cp.has_tensor(nx + "eh_proj_embd.weight") &&
          cp.has_tensor(nx + "eh_proj_hidden.weight"),
          "FITQ MTP checkpoint expected split eh_proj tensors");
    const std::vector<float> en_h(input.begin(), input.begin() + h);
    const std::vector<float> hn_h(input.begin(), input.begin() + size_t(hc) * h);
    ::Device<float> d_en(h), d_hn(size_t(hc) * h), d_eout(h), d_res(size_t(hc) * h);
    d_en.put(en_h);
    d_hn.put(hn_h);
    cp.project(nx + "eh_proj_embd.weight", d_en.p, d_eout.p, h, h, 1);
    cp.project(nx + "eh_proj_hidden.weight", d_hn.p, d_res.p, h, h, hc);
    tqllm_cuda::fn_add_broadcast_f32(d_eout.p, d_res.p, h, hc, 1, nullptr);
    const auto got_eh = d_res.get();
    const auto ref_e = dense_cpu(cp, nx + "eh_proj_embd.weight", en_h);
    std::vector<float> ref_eh(size_t(hc) * h);
    for (int s = 0; s < hc; ++s) {
        const auto ref_h = dense_cpu(cp, nx + "eh_proj_hidden.weight", std::span(hn_h).subspan(size_t(s) * h, h));
        for (int c = 0; c < h; ++c) ref_eh[size_t(s) * h + c] = ref_h[c] + ref_e[c];
    }
    double eh_err = 0;
    require_relative(got_eh, ref_eh, 1e-5, "FITQ MTP split eh_proj", &eh_err);
    std::printf("FITQ MTP: preload, draft_head (device/into/many), park/unpark, split eh_proj (%.3g) passed\n", eh_err);
}

} // namespace

void check_fitq_mtp_kernels() {
    for (int h_dim : {256, 259}) {
        constexpr int hc = 4, n = 3;
        std::vector<float> src_h(size_t(n) * h_dim), dst_h(size_t(n) * hc * h_dim);
        for (size_t i = 0; i < src_h.size(); ++i) src_h[i] = float(int(i % 23) - 11) * 0.125f;
        for (size_t i = 0; i < dst_h.size(); ++i) dst_h[i] = float(int(i % 29) - 14) * 0.25f;
        std::vector<float> expected = dst_h;
        for (int tok = 0; tok < n; ++tok)
            for (int s = 0; s < hc; ++s)
                for (int c = 0; c < h_dim; ++c)
                    expected[(size_t(tok) * hc + s) * h_dim + c] += src_h[size_t(tok) * h_dim + c];
        ::Device<float> d_src(src_h.size()), d_dst(dst_h.size());
        d_src.put(src_h);
        d_dst.put(dst_h);
        tqllm_cuda::fn_add_broadcast_f32(d_src.p, d_dst.p, h_dim, hc, n, nullptr);
        const auto got = d_dst.get();
        check(got == expected, "fn_add_broadcast_f32 mismatch at h=" + std::to_string(h_dim));
        bool threw = false;
        try { tqllm_cuda::fn_add_broadcast_f32(nullptr, d_dst.p, h_dim, hc, n, nullptr); }
        catch (const std::invalid_argument &) { threw = true; }
        check(threw, "fn_add_broadcast_f32 must reject null pointer");
    }
    std::puts("fn_add_broadcast_f32 (h=256, h=259, null guard): PASS");
}

void check_fitq_layer(const char * dir) {
    std::string source(dir);
    char * argv[] = {nullptr, nullptr, source.data()};
    Checkpoint cp(3, argv);
    cp.resident = true;
    const auto & c = cp.config;
    const int h = c.hidden, width = h * c.hc;
    MixedExpertCache cache(c.layers, c.experts, h, c.expert_ff, 1, 1,
                           [](int, int) -> std::array<ExpertPayload, 3> {
                               throw std::runtime_error("dense pass fetched an expert");
                           }, nullptr);
    Fixtures fixtures;
    DecodeModel model(cp, fixtures, cache, 1024);
    std::vector<float> input(width);
    for (int i = 0; i < width; ++i) input[i] = float((i * 43 % 193) - 96) / 128.f;
    auto residual = std::make_unique<::Device<float>>(width);
    residual->put(input);
    ::Device<float> wide(width), inject(c.hc), weights(c.topk), shared(1), down(h);
    ::Device<int> routed(c.topk);
    ::Device<__half> xr(h);
    const DecodeModel::PrefillSink sink{wide.p, inject.p, xr.p, routed.p, weights.p, shared.p, down.p, 0};
    model.layer_forward_step(0, residual, 1, nullptr, nullptr, cache, nullptr, &sink, true);
    // Independent FP32/FP64 mixer reductions can cross BF16 and A8 rounding
    // boundaries between projections. Test single projections more tightly.
    constexpr double residual_limit = 2e-3;
    double error;
    require_relative(wide.get(), layer0_residual(cp, input), residual_limit, "layer 0 residual before routed experts", &error);
    std::printf("layer 0 residual before routed experts: %.3g max/peak (limit %.3g)\n", error, residual_limit);

    const auto row = std::span(input).first(h);
    constexpr int n = 65;
    std::vector<float> repeated(size_t(n) * h);
    for (int t = 0; t < n; ++t) std::copy(row.begin(), row.end(), repeated.begin() + size_t(t) * h);
    ::Device<float> x(repeated.size());
    x.put(repeated);
    for (const char * name : {"blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight", "blk.3.attn_k.weight",
                              "blk.3.attn_v.weight", "blk.3.indexer.q_proj.weight", "blk.3.indexer.k_proj.weight"}) {
        const auto ref = dense_cpu(cp, name, row);
        ::Device<float> out(ref.size());
        cp.project(name, x.p, out.p, h, int(ref.size()), 1);
        require_relative(out.get(), ref, 1e-5, name, &error);
        std::printf("%s: exact projection %.3g max/peak (limit 1e-5)\n", name, error);
    }
    const std::string name = "blk.0.attn_qkv.weight";
    const int rows = int(cp.file(name).file().tensors.at(name).ne[1]);
    ::Device<float> decode_row(rows), y(size_t(n) * rows);
    check(!cp.takes_half_input(name), "packed projection expects full FP32 input");
    cp.project(name, x.p, decode_row.p, h, rows, 1);
    const auto decode = decode_row.get();
    cp.project(name, x.p, y.p, h, rows, n);
    const auto prefill = y.get();
    for (int t = 0; t < n; ++t)
        check(std::equal(decode.begin(), decode.end(), prefill.begin() + size_t(t) * rows), "Checkpoint decode/prefill bits");

    const auto logits = cp.head_logits_device(x.p, 1);
    const auto head_ref = dense_cpu(cp, "output.weight", row, 32, false);
    require_relative(std::span(logits).first(head_ref.size()), head_ref, 7e-7, "Checkpoint head A8", &error);
    check(cp.park_heads() > 0, "FITQ head did not park");
    {
        ::Device<uint8_t> poison(size_t(64) << 20);
        ck(cudaMemset(poison.p, 0xa5, poison.count));
        cp.unpark_heads();
    }
    check(cp.head_logits_device(x.p, 1) == logits, "FITQ head logits differ after park/unpark");
    std::printf("Checkpoint: 1/65-token packed projection bit-exact; real LM head %.3g max/peak (32 logits); park/unpark exact\n", error);
    check_routed_layer(cp, fixtures, input);
}

void check_fitq_mtp_layer(const char * dir) {
    // Run in a fresh scope after check_fitq_layer releases its Checkpoint/Cache to avoid doubling peak VRAM.
    std::vector<float> input(8192);
    for (size_t i = 0; i < input.size(); ++i) input[i] = float((int(i) * 43 % 193) - 96) / 128.f;
    check_fitq_mtp(dir, input);
}
