// CUDA kernel numerical parity check for Looped Qwen4 / Flash-Next against exact FP32 CPU reference.
#include "fn_loop_cuda.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace tqllm::flashnext;

namespace {

std::filesystem::path write_synthetic_adapter(const std::filesystem::path & dir) {
    std::filesystem::create_directories(dir);
    const std::string json = R"({
  "version": 3,
  "T_max": 3,
  "loop_config": {
    "mode": "gated_workspace",
    "core_start": 4,
    "core_end": 8,
    "num_passes": 3,
    "max_passes": 4,
    "hc_count": 4,
    "hidden_size": 16,
    "entry_rank": 4,
    "mixer_rank": 4,
    "lora_rank": 4,
    "lora_alpha": 8.0,
    "coda_lora_layers": 2,
    "per_pass_conditioning": true,
    "delta_rms_match": true,
    "loop_cd_omega": 0.15,
    "loop_cd_ref": "first",
    "loop_cd_rms_match": true,
    "loop_cd_rms_mode": "per_stream",
    "loop_cd_thinking": true
  }
})";
    const auto jp = dir / "ckpt_cuda_test.json";
    { std::ofstream jf(jp, std::ios::binary); jf.write(json.data(), std::streamsize(json.size())); }

    struct Entry { std::string name; std::vector<int64_t> shape; std::vector<float> data; };
    const int hc = 4, d = 16, width = hc * d, rank = 4, ep = 3;
    auto seq_vec = [](size_t n, float scale, float off) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = scale * std::sin(0.37f * float(i + 1)) + off;
        return v;
    };
    std::vector<Entry> ents;
    ents.push_back({"workspace_entry.norm_s.weight", {width}, seq_vec(size_t(width), 0.2f, 1.0f)});
    ents.push_back({"workspace_entry.norm_a.weight", {width}, seq_vec(size_t(width), 0.15f, 0.9f)});
    ents.push_back({"workspace_entry.entry_a", {rank, 2 * width}, seq_vec(size_t(rank) * 2 * width, 0.25f, 0.0f)});
    ents.push_back({"workspace_entry.entry_b", {width, rank}, seq_vec(size_t(width) * rank, 0.2f, 0.0f)});
    ents.push_back({"workspace_entry.g_state_base", {width}, seq_vec(size_t(width), 0.3f, 0.1f)});
    ents.push_back({"workspace_entry.g_mix_base", {width}, seq_vec(size_t(width), 0.4f, -0.1f)});
    ents.push_back({"workspace_entry.g_state_pass", {ep, width}, seq_vec(size_t(ep) * width, 0.08f, 0.02f)});
    ents.push_back({"workspace_entry.g_state_rem", {ep, width}, seq_vec(size_t(ep) * width, 0.06f, -0.01f)});
    ents.push_back({"workspace_entry.g_mix_pass", {ep, width}, seq_vec(size_t(ep) * width, 0.1f, 0.03f)});
    ents.push_back({"workspace_entry.g_mix_rem", {ep, width}, seq_vec(size_t(ep) * width, 0.07f, -0.02f)});

    ents.push_back({"core_steps.3.mixer.norm.weight", {width}, seq_vec(size_t(width), 0.25f, 1.0f)});
    ents.push_back({"core_steps.3.mixer.mix_a", {rank, width}, seq_vec(size_t(rank) * width, 0.22f, 0.0f)});
    ents.push_back({"core_steps.3.mixer.mix_b", {width, rank}, seq_vec(size_t(width) * rank, 0.19f, 0.0f)});
    ents.push_back({"core_steps.3.mixer.gamma", {width}, seq_vec(size_t(width), 0.25f, 0.05f)});
    ents.push_back({"core_steps.3.mixer.delta_kappa", {width}, seq_vec(size_t(width), 0.35f, -0.05f)});
    ents.push_back({"core_steps.3.mixer.gamma_pass", {ep, width}, seq_vec(size_t(ep) * width, 0.05f, 0.0f)});
    ents.push_back({"core_steps.3.mixer.gamma_rem", {ep, width}, seq_vec(size_t(ep) * width, 0.04f, 0.01f)});
    ents.push_back({"core_steps.3.mixer.dkappa_pass", {ep, width}, seq_vec(size_t(ep) * width, 0.06f, -0.01f)});
    ents.push_back({"core_steps.3.mixer.dkappa_rem", {ep, width}, seq_vec(size_t(ep) * width, 0.03f, 0.02f)});

    std::string hdr = "{";
    size_t offset = 0;
    for (size_t i = 0; i < ents.size(); ++i) {
        if (i) hdr += ",";
        const size_t nbytes = ents[i].data.size() * 4;
        hdr += "\"" + ents[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t k = 0; k < ents[i].shape.size(); ++k) hdr += (k ? "," : "") + std::to_string(ents[i].shape[k]);
        hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + nbytes) + "]}";
        offset += nbytes;
    }
    hdr += "}";
    while ((hdr.size() & 7) != 0) hdr.push_back(' ');

    const auto sp = dir / "ckpt_cuda_test.safetensors";
    std::ofstream sf(sp, std::ios::binary);
    const uint64_t hlen = hdr.size();
    sf.write(reinterpret_cast<const char *>(&hlen), 8);
    sf.write(hdr.data(), std::streamsize(hdr.size()));
    for (const auto & e : ents) sf.write(reinterpret_cast<const char *>(e.data.data()), std::streamsize(e.data.size() * 4));
    return sp;
}

float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return 1e9f;
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("qwen4-loop-cuda: SKIP (no CUDA device)\n");
        return 77;
    }
    const auto dir = std::filesystem::temp_directory_path() / "tqllm_qwen4_loop_cuda_test";
    const auto st_path = write_synthetic_adapter(dir);

    auto run_for_path = [&](const std::string & p, int layers, int hidden, int hc, const std::vector<int> & ple, float tol) {
        auto lad = LoopAdapter::load(p, layers, hidden, hc, ple);
        const int n = 4, width = hidden * hc;
        std::vector<float> anchor(size_t(n) * width), sprev(size_t(n) * width), x_in(size_t(n) * width);
        for (size_t i = 0; i < anchor.size(); ++i) {
            anchor[i] = 0.5f * std::sin(0.11f * float(i + 1));
            sprev[i] = 0.7f * std::cos(0.17f * float(i + 1));
            x_in[i] = 0.4f * std::sin(0.23f * float(i + 3));
        }

        cublasHandle_t blas = nullptr;
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return 2;
        LoopScratch sc;
        sc.ensure(n, width, hc, lad->max_rank());

        Device<float> d_a(anchor.size()), d_s(sprev.size()), d_x(x_in.size()), d_out(anchor.size());
        d_a.put(anchor);
        d_s.put(sprev);
        d_x.put(x_in);

        for (int pass : {1, 2}) {
            const int p_idx = pass - 1;
            const int rem_idx = lad->num_passes() - 1 - pass;
            std::vector<float> cpu_we(anchor.size());
            workspace_entry_cpu(lad->cfg, lad->host.entry, anchor.data(), sprev.data(), cpu_we.data(), n, p_idx, rem_idx);
            lad->run_workspace_entry(blas, d_a.p, d_s.p, d_out.p, n, pass, sc, nullptr);
            cudaDeviceSynchronize();
            const float dwe = max_diff(cpu_we, d_out.get());
            if (dwe > tol) {
                std::fprintf(stderr, "FAIL workspace_entry pass=%d diff=%g > %g\n", pass, dwe, tol);
                cublasDestroy(blas);
                return 1;
            }
        }

        for (int ci = 0; ci < lad->cfg.core_layers(); ++ci) {
            if (!lad->host.mixers[size_t(ci)].present || lad->host.mixers[size_t(ci)].identity) continue;
            for (int pass : {1, 2}) {
                const int p_idx = pass - 1;
                const int rem_idx = lad->num_passes() - 1 - pass;
                std::vector<float> cpu_mx(x_in.size());
                cross_pass_mixer_cpu(lad->cfg, lad->host.mixers[size_t(ci)], x_in.data(), sprev.data(), cpu_mx.data(), n, p_idx, rem_idx);
                lad->run_cross_pass_mixer(blas, ci, d_x.p, d_s.p, d_out.p, n, pass, sc, nullptr);
                cudaDeviceSynchronize();
                const float dmx = max_diff(cpu_mx, d_out.get());
                if (dmx > tol) {
                    std::fprintf(stderr, "FAIL cross_pass_mixer ci=%d pass=%d diff=%g > %g\n", ci, pass, dmx, tol);
                    cublasDestroy(blas);
                    return 1;
                }
            }
        }

        std::vector<uint8_t> hmask = {1, 0, 1, 0};
        Device<uint8_t> d_mask{size_t(n)};
        d_mask.put(hmask);
        std::vector<float> cpu_cd(anchor.size());
        loop_cd_hidden_cpu(lad->cfg, sprev.data(), anchor.data(), hmask.data(), cpu_cd.data(), n);
        lad->run_loop_cd(d_s.p, d_a.p, d_mask.p, d_out.p, n, lad->num_passes(), nullptr);
        cudaDeviceSynchronize();
        const float dcd = max_diff(cpu_cd, d_out.get());
        cublasDestroy(blas);
        if (dcd > tol) {
            std::fprintf(stderr, "FAIL loop_cd diff=%g > %g\n", dcd, tol);
            return 1;
        }
        return 0;
    };

    if (run_for_path(st_path.string(), 10, 16, 4, {}, 1e-4f) != 0) return 1;
    if (const char * real_ckpt = std::getenv("TQLLM_LOOP_CKPT"); real_ckpt && *real_ckpt) {
        if (run_for_path(real_ckpt, 40, 2048, 4, {}, 2e-4f) != 0) return 1;
        std::printf("qwen4-loop-cuda: PASS (synthetic + real ckpt verified)\n");
    } else {
        std::printf("qwen4-loop-cuda: PASS\n");
    }
    std::filesystem::remove_all(dir);
    return 0;
}
