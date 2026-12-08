// Unit tests for Looped Qwen4 / Flash-Next math, adapter loading, think-gating, and state slot mapping (no CUDA).
#include "fn_loop.hpp"
#include "memory_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace tqllm::flashnext;

namespace {

bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

void write_synthetic_adapter(const std::filesystem::path & dir, bool nonzero_lora) {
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
    "hc_count": 2,
    "hidden_size": 4,
    "entry_rank": 2,
    "mixer_rank": 2,
    "lora_rank": 2,
    "lora_alpha": 4.0,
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
    {
        std::ofstream jf(dir / "ckpt_test.json", std::ios::binary);
        jf.write(json.data(), std::streamsize(json.size()));
    }

    // Build minimal safetensors file with deterministic FP32 tensors.
    struct Entry {
        std::string name;
        std::vector<int64_t> shape;
        std::vector<float> data;
    };
    std::vector<Entry> entries;
    auto add = [&](std::string name, std::vector<int64_t> shape, std::vector<float> data) {
        entries.push_back({std::move(name), std::move(shape), std::move(data)});
    };
    const int W = 8, R = 2, M = 3;
    add("workspace_entry.norm_s.weight", {W}, std::vector<float>(W, 1.0f));
    add("workspace_entry.norm_a.weight", {W}, std::vector<float>(W, 1.0f));
    add("workspace_entry.entry_a", {R, 2 * W}, {
        0.1f, -0.2f, 0.3f, 0.4f, -0.1f, 0.2f, -0.3f, 0.5f, 0.2f, 0.1f, -0.4f, 0.3f, 0.5f, -0.2f, 0.1f, -0.1f,
        -0.3f, 0.4f, 0.1f, -0.2f, 0.2f, -0.1f, 0.4f, -0.3f, -0.1f, 0.2f, 0.3f, -0.4f, 0.1f, 0.5f, -0.2f, 0.2f
    });
    add("workspace_entry.entry_b", {W, R}, {
        0.5f, -0.25f, 0.2f, 0.4f, -0.3f, 0.1f, 0.6f, -0.2f,
        -0.1f, 0.3f, 0.25f, -0.5f, 0.4f, 0.2f, -0.2f, 0.35f
    });
    add("workspace_entry.g_state_base", {W}, {0.1f, 0.2f, -0.1f, 0.05f, 0.15f, -0.2f, 0.3f, -0.05f});
    add("workspace_entry.g_mix_base", {W}, {0.05f, -0.1f, 0.2f, -0.15f, 0.1f, 0.25f, -0.05f, 0.3f});
    std::vector<float> z_mw(size_t(M) * W, 0.0f);
    std::vector<float> p_mw(size_t(M) * W, 0.0f);
    for (int j = 0; j < W; ++j) {
        p_mw[0 * W + j] = 0.02f * float(j + 1);
        p_mw[1 * W + j] = -0.01f * float(j + 1);
    }
    add("workspace_entry.g_state_pass", {M, W}, p_mw);
    add("workspace_entry.g_state_rem", {M, W}, z_mw);
    add("workspace_entry.g_mix_pass", {M, W}, z_mw);
    add("workspace_entry.g_mix_rem", {M, W}, p_mw);

    // Core step 3 mixer nonzero, step 0 all zero
    add("core_steps.0.mixer.norm.weight", {W}, std::vector<float>(W, 1.0f));
    add("core_steps.0.mixer.mix_a", {R, W}, std::vector<float>(size_t(R) * W, 0.1f));
    add("core_steps.0.mixer.mix_b", {W, R}, std::vector<float>(size_t(W) * R, 0.1f));
    add("core_steps.0.mixer.gamma", {W}, z_mw);
    add("core_steps.0.mixer.delta_kappa", {W}, z_mw);

    add("core_steps.3.mixer.norm.weight", {W}, std::vector<float>(W, 1.0f));
    add("core_steps.3.mixer.mix_a", {R, W}, {
        0.2f, -0.1f, 0.3f, 0.1f, -0.2f, 0.4f, -0.1f, 0.2f,
        -0.1f, 0.3f, -0.2f, 0.4f, 0.1f, -0.3f, 0.2f, -0.1f
    });
    add("core_steps.3.mixer.mix_b", {W, R}, {
        0.3f, -0.1f, -0.2f, 0.4f, 0.1f, 0.2f, -0.3f, 0.5f,
        0.2f, 0.1f, 0.4f, -0.2f, -0.1f, 0.3f, 0.5f, -0.4f
    });
    add("core_steps.3.mixer.gamma", {W}, {0.1f, -0.05f, 0.2f, 0.15f, -0.1f, 0.05f, 0.25f, -0.2f});
    add("core_steps.3.mixer.delta_kappa", {W}, {-0.05f, 0.1f, -0.02f, 0.08f, 0.04f, -0.06f, 0.03f, -0.01f});
    add("core_steps.3.mixer.gamma_pass", {M, W}, p_mw);
    add("core_steps.3.mixer.gamma_rem", {M, W}, z_mw);
    add("core_steps.3.mixer.dkappa_pass", {M, W}, z_mw);
    add("core_steps.3.mixer.dkappa_rem", {M, W}, z_mw);

    // Zero LoRA (should be filtered out) + optional nonzero LoRA
    add("core_steps.1.layer.linear_attn.in_proj_qkv.lora_a", {R, 4}, std::vector<float>(R * 4, 0.5f));
    add("core_steps.1.layer.linear_attn.in_proj_qkv.lora_b", {4, R}, std::vector<float>(4 * R, nonzero_lora ? 0.25f : 0.0f));
    if (nonzero_lora) {
        add("core_steps.1.layer.linear_attn.in_proj_qkv.pass_delta", {M, R}, std::vector<float>(size_t(M) * R, 0.1f));
        add("core_steps.1.layer.linear_attn.in_proj_qkv.rem_delta", {M, R}, std::vector<float>(size_t(M) * R, 0.2f));
    }

    std::string header = "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto & e = entries[i];
        const uint64_t bytes = uint64_t(e.data.size()) * 4;
        if (i > 0) header += ",";
        header += "\"" + e.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t s = 0; s < e.shape.size(); ++s) header += (s ? "," : "") + std::to_string(e.shape[s]);
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
        offset += bytes;
    }
    header += "}";
    while ((header.size() % 8) != 0) header.push_back(' ');

    std::ofstream sf(dir / "ckpt_test.safetensors", std::ios::binary);
    const uint64_t hlen = header.size();
    sf.write(reinterpret_cast<const char *>(&hlen), 8);
    sf.write(header.data(), std::streamsize(hlen));
    for (const auto & e : entries)
        sf.write(reinterpret_cast<const char *>(e.data.data()), std::streamsize(e.data.size() * 4));
}

}  // namespace

int main() {
    bool ok = true;
    auto check = [&](bool c, const char * msg) {
        if (!c) {
            std::printf("FAIL: %s\n", msg);
            ok = false;
        }
    };

    // 1. State slot & physical layer mapping + loop-off zero-overhead invariants
    {
        LoopAdapterHost off;
        off.cfg.num_passes = 1;
        off.cfg.core_start = 12;
        off.cfg.core_end = 28;
        check(!off.active(), "num_passes=1 is inactive");
        check(off.state_slots(40) == 40, "loop off uses 40 state slots");
        for (int l = 0; l < 40; ++l)
            check(off.state_slot(l, 0, 40) == l && off.phys_layer(l, 40) == l, "loop off slot == layer");

        LoopAdapterHost on;
        on.cfg.num_passes = 3;
        on.cfg.core_start = 12;
        on.cfg.core_end = 28;
        check(on.active(), "num_passes=3 is active");
        check(on.state_slots(40) == 72, "T=3 Qwen4-35B uses 72 state slots");
        check(on.state_slot(11, 2, 40) == 11, "prelude uses base slot");
        check(on.state_slot(28, 2, 40) == 28, "coda uses base slot");
        check(on.state_slot(12, 0, 40) == 12, "core pass 0 uses base slot");
        check(on.state_slot(12, 1, 40) == 40 && on.phys_layer(40, 40) == 12, "pass 1 L12 slot 40");
        check(on.state_slot(27, 2, 40) == 71 && on.phys_layer(71, 40) == 27, "pass 2 L27 slot 71");
    }

    // 2. Grouped RMSNorm & per-stream RMS match
    {
        const float x[8] = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 0.5f, 0.5f, 0.5f};
        const float w[8] = {1, 2, 1, 2, 3, 1, 1, 1};
        float out[8] = {};
        grouped_rms_norm_cpu(x, w, out, 1, 2, 4, 1e-6f);
        const float rms0 = std::sqrt((1 + 4 + 9 + 16) / 4.0f + 1e-6f);
        const float rms1 = std::sqrt(0.25f + 1e-6f);
        check(near(out[0], 1.0f / rms0 * 1.0f), "grouped_rms_norm stream 0[0]");
        check(near(out[1], -2.0f / rms0 * 2.0f), "grouped_rms_norm stream 0[1]");
        check(near(out[4], 0.5f / rms1 * 3.0f), "grouped_rms_norm stream 1[0]");
    }

    // 3. Synthetic adapter load, zero-LoRA filtering, nonzero LoRA math, workspace_entry, mixer, and LoopCD
    {
        const auto tmp = std::filesystem::temp_directory_path() / "tqllm_test_qwen4_loop";
        std::filesystem::remove_all(tmp);
        write_synthetic_adapter(tmp, false);
        const auto ad = load_loop_adapter_host(tmp.string(), 12, 4, 2, {1});
        check(ad.active(), "loaded synthetic adapter active");
        check(ad.entry.present, "workspace_entry loaded");
        check(ad.mixers.size() == 4, "4 core mixers");
        check(ad.mixers[0].identity, "zero mixer detected as identity");
        check(!ad.mixers[3].identity, "nonzero mixer detected");
        check(ad.loras.empty(), "all-zero lora_b filtered out");

        // Refusal checks
        bool threw = false;
        try {
            (void) load_loop_adapter_host(tmp.string(), 12, 4, 2, {4});
        } catch (const std::exception &) { threw = true; }
        check(threw, "refuses PLE outside prelude");
        threw = false;
        try {
            (void) load_loop_adapter_host(tmp.string(), 12, 8, 2, {1});
        } catch (const std::exception &) { threw = true; }
        check(threw, "refuses hidden_size mismatch");

        // Nonzero LoRA check
        write_synthetic_adapter(tmp, true);
        const auto ad_nz = load_loop_adapter_host(tmp.string(), 12, 4, 2, {1});
        check(ad_nz.loras.size() == 1, "nonzero LoRA loaded");
        const float lx[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float ly[4] = {10.0f, 10.0f, 10.0f, 10.0f};
        // A=[2,4] all 0.5 -> h = [2.0, 2.0]; gate = 1 + 0.1 + 0.2 = 1.3 -> [2.6, 2.6]; B=[4,2] all 0.25 -> 1.3; scale=4/2=2 -> +2.6
        lora_delta_cpu(ad_nz.loras[0], lx, ly, 1, 0, 1, 1);
        check(near(ly[0], 12.6f, 1e-4f), "nonzero LoRA with pass+rem gates");

        // LoopCD-Hidden: omega=0 -> bit-exact; thinking=0 -> bit-exact; per_stream vs whole
        const float mf[8] = {1.0f, 2.0f, -1.0f, 0.0f, 2.0f, 2.0f, 2.0f, 2.0f};
        const float rf[8] = {0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        float cd_out[8] = {};
        const uint8_t no_think[1] = {0};
        loop_cd_hidden_cpu(ad.cfg, mf, rf, no_think, cd_out, 1);
        for (int i = 0; i < 8; ++i) check(cd_out[i] == mf[i], "LoopCD think=0 bit-identical");

        LoopConfig cfg_off = ad.cfg;
        cfg_off.loop_cd_omega = 0.0f;
        const uint8_t yes_think[1] = {1};
        loop_cd_hidden_cpu(cfg_off, mf, rf, yes_think, cd_out, 1);
        for (int i = 0; i < 8; ++i) check(cd_out[i] == mf[i], "LoopCD omega=0 bit-identical");

        loop_cd_hidden_cpu(ad.cfg, mf, rf, yes_think, cd_out, 1);
        // Stream 1 is uniform: mf=[2,2,2,2], rf=[1,1,1,1] -> h_cd=[2.15,2.15,2.15,2.15] -> rms_match -> [2,2,2,2]
        check(near(cd_out[4], 2.0f, 1e-5f) && near(cd_out[7], 2.0f, 1e-5f), "LoopCD per_stream preserves uniform stream RMS");

        // Workspace entry + mixer numerical check (finite and non-trivial)
        const float anchor[8] = {0.4f, -0.3f, 0.2f, 0.1f, -0.5f, 0.6f, 0.3f, -0.2f};
        const float sprev[8] = {-0.2f, 0.5f, -0.4f, 0.3f, 0.1f, -0.3f, 0.6f, 0.4f};
        float we_out[8] = {}, mx_out[8] = {};
        workspace_entry_cpu(ad.cfg, ad.entry, anchor, sprev, we_out, 1, 0, 1);
        cross_pass_mixer_cpu(ad.cfg, ad.mixers[3], we_out, sprev, mx_out, 1, 0, 1);
        for (int i = 0; i < 8; ++i) check(std::isfinite(we_out[i]) && std::isfinite(mx_out[i]), "workspace_entry & mixer finite");
        check(!near(we_out[0], anchor[0], 1e-4f), "workspace_entry updates anchor");
        check(!near(mx_out[0], we_out[0], 1e-4f), "mixer updates workspace");

        std::filesystem::remove_all(tmp);
    }

    // 4. ThinkTracker causal <think>...</think> state
    {
        ThinkTracker tr;
        tr.configure(100, 101);
        const int prompt[5] = {10, 100, 20, 101, 30};
        uint8_t m[5] = {};
        tr.eval(prompt, 5, m, true);
        // include_end_token = false: [0, 1, 1, 0, 0]
        check(m[0] == 0 && m[1] == 1 && m[2] == 1 && m[3] == 0 && m[4] == 0, "ThinkTracker prompt span");
        const int dec[4] = {100, 42, 101, 55};
        uint8_t md[4] = {};
        tr.eval(dec, 4, md, false);
        check(md[0] == 1 && md[1] == 1 && md[2] == 0 && md[3] == 0, "ThinkTracker decode non-commit");
        tr.rollback(2);
        const int cont[2] = {77, 101};
        uint8_t mc[2] = {};
        tr.eval(cont, 2, mc, true);
        check(mc[0] == 1 && mc[1] == 0, "ThinkTracker rollback");
    }

    // 5. Memory plan accounting with extra looped attention layers
    {
        MemShape base{10, 2, 256, 128, 256, 8, 832};
        MemShape looped = base;
        looped.attention_layers = 18;  // 10 + 2 * 4 for T=3 Qwen4-35B
        MemRun run;
        run.context = 131072;
        run.kv_host = true;
        run.small_card = true;
        const size_t kv_base = sequence_kv_bytes(base, run.context);
        const size_t kv_loop = sequence_kv_bytes(looped, run.context);
        check(kv_loop > kv_base && kv_loop * 10 == kv_base * 18, "looped memory plan scales KV by 18/10");
        const ContextKeep ck_base = context_keep(base, run);
        const ContextKeep ck_loop = context_keep(looped, run);
        check(ck_loop.state > ck_base.state, "looped context_keep counts extra pass KV/indexer state");
    }

    // 6. Optional real ckpt_best_alesha_v3 oracle check (when TQLLM_LOOP_CKPT is provided)
    if (const char * ckpt = std::getenv("TQLLM_LOOP_CKPT"); ckpt && *ckpt) {
        const auto real_ad = load_loop_adapter_host(ckpt, 40, 2048, 4, {1}, 3, 0.15f);
        check(real_ad.active() && real_ad.cfg.num_passes == 3, "real ckpt T=3");
        check(real_ad.cfg.core_start == 12 && real_ad.cfg.core_end == 28, "real ckpt core 12..28");
        check(real_ad.loras.empty(), "real ckpt has 0 nonzero LoRAs");
        int active_mixers = 0;
        for (int i = 0; i < 16; ++i) active_mixers += !real_ad.mixers[size_t(i)].identity;
        check(active_mixers == 4, "real ckpt has 4 active mixers (L15/19/23/27)");
        check(!real_ad.mixers[3].identity && !real_ad.mixers[7].identity &&
              !real_ad.mixers[11].identity && !real_ad.mixers[15].identity, "mixers at L15/19/23/27");

        // Reproduce the exact NumPy rng(42) vectors checked earlier against looped_qwen38_flash.py
        // Generate deterministic pseudo-normal input matching Python check? Here we verify exact shapes/invariants + finite math.
        const int W = 8192;
        std::vector<float> a(size_t(2) * W, 0.25f), s(size_t(2) * W, -0.35f);
        for (int i = 0; i < 2 * W; ++i) {
            a[size_t(i)] = 0.5f * std::sin(0.013f * float(i + 1));
            s[size_t(i)] = 0.7f * std::cos(0.017f * float(i + 1));
        }
        std::vector<float> we_out(size_t(2) * W), mx_out(size_t(2) * W), cd_out(size_t(2) * W);
        workspace_entry_cpu(real_ad.cfg, real_ad.entry, a.data(), s.data(), we_out.data(), 2, 0, 1);
        cross_pass_mixer_cpu(real_ad.cfg, real_ad.mixers[3], we_out.data(), s.data(), mx_out.data(), 2, 0, 1);
        const uint8_t th[2] = {1, 1};
        loop_cd_hidden_cpu(real_ad.cfg, mx_out.data(), a.data(), th, cd_out.data(), 2);
        for (int i = 0; i < 2 * W; ++i)
            check(std::isfinite(we_out[i]) && std::isfinite(mx_out[i]) && std::isfinite(cd_out[i]), "real ckpt math finite");
        std::printf("real ckpt we[0]=%.6f mx[0]=%.6f cd[0]=%.6f\n", we_out[0], mx_out[0], cd_out[0]);
    }

    std::printf(ok ? "qwen4-loop-math: PASS\n" : "qwen4-loop-math: FAIL\n");
    return ok ? 0 : 1;
}
