// NemoChonk with dense weights stored as GGML_NVFP4G against BF16 weights converted by --dense-quant nvfp4: same tokens and logits.
// Part of test-nemochonk-cuda-parity (CUDA only).
#include "nemochonk_mini_model.hpp"

#include "nemochonk_cuda_impl.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace nemochonk_test {

namespace {
// The BF16 matrices of g that --dense-quant nvfp4 converts at load, stored as GGML_NVFP4G instead; returns how many.
int store_dense_as_nvfp4g(GgufWriter & g) {
    using namespace tqllm;
    std::vector<void *> device;
    int stored = 0;
    for (auto & t : g.tensors) {
        if (t.type != GGML_BF16 || t.name == "token_embd.weight" || nemochonk_name_is_dense_quant_sensitive(t.name)) continue;
        const int cols = int(t.ne[0]), rows = int(t.ne[1]);
        if (cols % 128 || !nemochonk_should_quantize_dense_mat(GGML_BF16, rows, cols, NemoChonkDenseQuant::NvFp4, false)) continue;
        const Mat m = load_dense_requant(t.bytes.data(), GGML_BF16, rows, cols, /*dst_fmt=*/2, [&](size_t bytes) {
            void * p = nullptr;
            CHECK(cudaMalloc(&p, bytes) == cudaSuccess);
            device.push_back(p);
            return p;
        }, nullptr);
        std::vector<uint8_t> w(size_t(rows) * size_t(cols) / 2), aux(size_t(rows) * (size_t(cols) / 16 + 4));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaMemcpy(w.data(), m.p, w.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(aux.data(), m.aux, aux.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        t.bytes = nvfp4g_blocks(w, aux, rows, cols);
        t.type = GGML_NVFP4G;
        ++stored;
    }
    for (void * p : device) cudaFree(p);
    return stored;
}
}  // namespace

void run_nemochonk_nvfp4g_parity_test(const std::filesystem::path & dir) {
    using namespace tqllm;
    constexpr int V = MiniDims::V, n_exp = MiniDims::n_exp;
    constexpr int latent = 128, ff_exp = 128;
    GgufWriter g = mini_nemochonk(latent, ff_exp, 256, [&](GgufWriter & gw, Rng & rng, const std::string & pl) {
        std::vector<char> up_all, dn_all;
        for (int e = 0; e < n_exp; ++e) {
            const auto q1 = quantize_mxfp4_both(rng.vec(size_t(ff_exp * latent), 0.2f), ff_exp, latent);
            const auto q2 = quantize_mxfp4_both(rng.vec(size_t(latent * ff_exp), 0.2f), latent, ff_exp);
            up_all.insert(up_all.end(), q1.ggml_bytes.begin(), q1.ggml_bytes.end());
            dn_all.insert(dn_all.end(), q2.ggml_bytes.begin(), q2.ggml_bytes.end());
        }
        gw.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4, {latent, ff_exp, n_exp}, up_all);
        gw.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4, {ff_exp, latent, n_exp}, dn_all);
    });

    const auto p_bf = dir / "nemochonk_bf16_nvfp4_ref.gguf", p_nv = dir / "nemochonk_stored_nvfp4g.gguf";
    g.write(p_bf);
    const int stored = store_dense_as_nvfp4g(g);
    CHECK(stored >= 20);
    g.write(p_nv);

    // a prompt long enough for the matrix-matrix kernels, then greedy steps; the logits of every step
    std::vector<uint32_t> prompt(150);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t(3 + (i * 7 + i / 9) % size_t(V - 3));
    auto run = [&](const std::filesystem::path & path, NemoChonkDenseQuant dq) {
        const GgufFile gf = gguf_open(path.string());
        const NemoChonkConfig cf = nemochonk_parse_config(gf);
        auto eng = make_nemochonk_engine(gf, cf, 256, {0, uint32_t(cf.n_layer)}, {}, size_t(8) << 20, size_t(64) << 20,
                                         nullptr, 0, false, true, -1, dq);
        for (const auto & w : static_cast<NemoChonkCuda &>(*eng).local) {
            if (w.is_gdp) { CHECK(w.gdp_qk_fused.type == 1018u && w.gdp_vg_fused.type == 1018u); }
            else { CHECK(w.dsa_qkv_fused.type == 1018u); }
        }
        std::vector<float> logits;
        CHECK(eng->prefill_state({prompt.begin(), prompt.end() - 1}, 0));
        uint32_t tok = prompt.back(), pos = uint32_t(prompt.size()) - 1;
        for (int i = 0; i < 12; ++i) {
            tok = eng->step(tok, pos++, true, nullptr);
            eng->synchronize();
            logits.resize(logits.size() + V);
            CHECK(cudaMemcpy(logits.data() + logits.size() - V, eng->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        return logits;
    };
    const auto at_load = run(p_bf, NemoChonkDenseQuant::NvFp4), from_file = run(p_nv, NemoChonkDenseQuant::Off);
    std::fprintf(stderr, "nemochonk: %d matrices stored as NVFP4: logits of 12 steps %s\n", stored, at_load == from_file ? "EQUAL" : "DIFFER");
    CHECK(at_load == from_file);
}

}  // namespace nemochonk_test
