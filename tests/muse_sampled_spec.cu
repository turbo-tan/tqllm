// Muse Glimmer 1.5: DFlash2 drafts at a temperature above 0 (#280).
#include "device_caps.hpp"
#include "formats/weight/quant_kernels.cuh"
#include "muse_engine.hpp"
#include "muse_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <tuple>
#include <vector>

namespace tqllm {

namespace mk = tqllm_muse;

namespace {
uint16_t f32_to_bf16_u16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
std::vector<char> make_det_bf16(uint64_t n, uint32_t seed, float amp) {
    std::vector<char> out(size_t(n) * 2u);
    uint32_t x = seed * 2654435761u + 17u;
    for (uint64_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        const float v = (float(x & 0xffffu) / 32768.0f - 1.0f) * amp;
        const uint16_t u = f32_to_bf16_u16(v);
        std::memcpy(out.data() + size_t(i) * 2u, &u, 2u);
    }
    return out;
}
std::vector<char> make_const_bf16(uint64_t n, float v) {
    std::vector<char> out(size_t(n) * 2u);
    const uint16_t u = f32_to_bf16_u16(v);
    for (uint64_t i = 0; i < n; ++i) {
        std::memcpy(out.data() + size_t(i) * 2u, &u, 2u);
    }
    return out;
}
void write_bf16_safetensors(
    const std::filesystem::path & path,
    const std::vector<std::tuple<std::string, std::vector<uint64_t>, std::vector<char>>> & items) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) hdr += ",";
        const auto & [nm, sh, raw] = items[i];
        hdr += "\"" + nm + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t j = 0; j < sh.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(sh[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + raw.size()) + "]}";
        off += raw.size();
    }
    hdr += "}";
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');
    const uint64_t hsz = hdr.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(&hsz), 8);
    f.write(hdr.data(), std::streamsize(hdr.size()));
    for (const auto & item : items) {
        f.write(std::get<2>(item).data(), std::streamsize(std::get<2>(item).size()));
    }
}
}  // namespace

int run_muse15_turn_reuse_case(const std::filesystem::path & dir, int gpu_count);  // muse_turns.cu, same model files

int run_muse15_sampled_spec_case(const std::filesystem::path & dir, int gpu_count) {
    const auto tqt_path = dir / "muse15_tqt3_3090_quant.gguf";
    if (!std::filesystem::exists(tqt_path)) {
        std::puts("FAIL [muse15_sampled_spec] missing tqt3 fixture");
        return 1;
    }
    const auto dfl_dir = dir / "muse15_bf16_dflash_hf";
    std::filesystem::create_directories(dfl_dir);
    {
        std::ofstream cfg(dfl_dir / "config.json");
        cfg << R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":512,)"
            << R"("num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,)"
            << R"("rms_norm_eps":1e-5,"vocab_size":64,"sliding_window":128,)"
            << R"("rope_parameters":{"rope_theta":500000.0},)"
            << R"("dflash_config":{"block_size":8,"mask_token_id":60,"target_layer_ids":[1,3],)"
            << R"("conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}})";
        std::vector<std::tuple<std::string, std::vector<uint64_t>, std::vector<char>>> st;
        auto add_det = [&](const std::string & nm, std::vector<uint64_t> sh, uint32_t seed, float amp) {
            uint64_t n = 1;
            for (auto d : sh) n *= d;
            st.emplace_back(nm, std::move(sh), make_det_bf16(n, seed, amp));
        };
        auto add_c = [&](const std::string & nm, std::vector<uint64_t> sh, float v) {
            uint64_t n = 1;
            for (auto d : sh) n *= d;
            st.emplace_back(nm, std::move(sh), make_const_bf16(n, v));
        };
        add_det("fc.weight", {256, 512}, 501, 0.08f);
        add_c("hidden_norm.weight", {256}, 1.0f);
        add_c("norm.weight", {256}, 1.0f);
        add_det("candidate_selector.hidden_projection.weight", {256, 256}, 502, 0.06f);
        add_det("candidate_selector.predecessor_codebook", {64, 256}, 503, 0.05f);
        add_det("candidate_selector.successor_codebook", {64, 256}, 504, 0.05f);
        for (uint32_t l = 0; l < 2; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const uint32_t b = 600u + l * 20u;
            add_c(p + "input_layernorm.weight", {256}, 1.0f);
            add_c(p + "post_attention_layernorm.weight", {256}, 1.0f);
            add_c(p + "self_attn.q_norm.weight", {128}, 1.0f);
            add_c(p + "self_attn.k_norm.weight", {128}, 1.0f);
            add_c(p + "attention_conv.base_kernel", {2, 2, 256}, 0.25f);
            add_c(p + "mlp_conv.base_kernel", {2, 2, 256}, 0.25f);
            add_det(p + "attention_conv.kernel_projection.weight", {64, 256}, b + 1, 0.05f);
            add_det(p + "mlp_conv.kernel_projection.weight", {64, 256}, b + 2, 0.05f);
            add_det(p + "self_attn.q_proj.weight", {512, 256}, b + 3, 0.08f);
            add_det(p + "self_attn.k_proj.weight", {256, 256}, b + 4, 0.08f);
            add_det(p + "self_attn.v_proj.weight", {256, 256}, b + 5, 0.08f);
            add_det(p + "self_attn.o_proj.weight", {256, 512}, b + 6, 0.08f);
            add_det(p + "mlp.gate_proj.weight", {512, 256}, b + 7, 0.08f);
            add_det(p + "mlp.up_proj.weight", {512, 256}, b + 8, 0.08f);
            add_det(p + "mlp.down_proj.weight", {256, 512}, b + 9, 0.08f);
        }
        write_bf16_safetensors(dfl_dir / "model.safetensors", st);
    }

    int cur_dev = 0, maj = 0, min = 0;
    cudaGetDevice(&cur_dev);
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, cur_dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, cur_dev);
    const bool qkv_ok = (maj >= 8 || (maj == 7 && min == 0));

    const GgufFile tgt_g = gguf_open(tqt_path.string());
    int fails = 0;
    struct SampledCfg {
        const char * name;
        float temp;
        float top_p;
        int top_k;
        float presence;
        float repeat;
        float frequency;
        uint64_t seed;
    };
    const SampledCfg sampled_cfgs[2] = {
        {"muse15_sampled_t08", 0.8f, 0.9f, 12, 0.0f, 1.0f, 0.0f, 42ull},
        {"muse15_sampled_pen", 0.8f, 0.95f, 16, 0.3f, 1.1f, 0.2f, 1337ull},
    };
    const std::vector<uint32_t> prompt = {1u, 4u, 7u, 11u};
    constexpr uint32_t kGenLen = 48u;  // crosses output position 32 (BN=32 attention tile boundary)

    uint64_t total_prop_lin = 0, total_acc_lin = 0;
    uint64_t total_prop_tree = 0, total_acc_tree = 0;
    std::vector<std::vector<uint32_t>> bf16_refs(2);

    const std::vector<const char *> kv_modes = qkv_ok
        ? std::vector<const char *>{"bf16", "q8/q8", "q4/q4"}
        : std::vector<const char *>{"bf16"};
    for (const char * kv : kv_modes) {
        auto spec_eng = make_muse_engine_gguf(tgt_g, "", 256u, dfl_dir.string(), kv);
        auto plain_ref = make_muse_engine_gguf(tgt_g, "", 256u, "", kv);
        for (size_t ci = 0; ci < 2u; ++ci) {
            const auto & sc = sampled_cfgs[ci];
            auto run_sampled = [&](tqllm::Engine & e, uint64_t * st) {
                e.set_sampling(sc.temp, sc.top_p, sc.top_k, sc.seed, sc.presence);
                e.set_penalties(sc.repeat, sc.frequency);
                e.set_ignore_eos(true);
                e.spec_begin(prompt, kGenLen, 0);
                while (e.spec_advance()) {}
                return e.spec_finish(st);
            };
            const auto s_plain = run_sampled(*plain_ref, nullptr);
            if (std::string(kv) == "bf16") bf16_refs[ci] = s_plain;
            spec_eng->set_tree(false);
            uint64_t st_lin[5]{};
            const auto s_lin = run_sampled(*spec_eng, st_lin);
            total_prop_lin += st_lin[1];
            total_acc_lin += st_lin[2];
            bool ok = (s_lin == s_plain) && (s_lin.size() == kGenLen) && (st_lin[1] > 0u);
            if (tqllm::has_mma_m16n8()) {
                spec_eng->set_tree(true);
                uint64_t st_tree[5]{};
                const auto s_tree = run_sampled(*spec_eng, st_tree);
                total_prop_tree += st_tree[1];
                total_acc_tree += st_tree[2];
                ok = ok && (s_tree == s_plain) && (s_tree.size() == kGenLen) && (st_tree[1] > 0u);
            }
            if (!ok) {
                std::printf("FAIL [%s:%s] eq_lin=%d prop_lin=%llu\n",
                            sc.name, kv, int(s_lin == s_plain), (unsigned long long)st_lin[1]);
                ++fails;
            }
        }
    }
    if (total_acc_lin == 0u || (tqllm::has_mma_m16n8() && total_acc_tree == 0u)) {
        std::printf("FAIL [muse15_sampled_spec] zero accepted drafts (lin=%llu tree=%llu)\n",
                    (unsigned long long)total_acc_lin, (unsigned long long)total_acc_tree);
        ++fails;
    }

    // Multi-slot batched sampled decoding (2 concurrent sampled slots with top-16 readback + drafting).
    {
        auto multi = make_muse_engine_gguf(tgt_g, "", 256u, dfl_dir.string(), "bf16", false, {}, {}, false, 2);
        for (int s = 0; s < 2; ++s) {
            const auto & sc = sampled_cfgs[size_t(s)];
            multi->select_slot(s);
            multi->set_sampling(sc.temp, sc.top_p, sc.top_k, sc.seed, sc.presence);
            multi->set_penalties(sc.repeat, sc.frequency);
            multi->set_ignore_eos(true);
            multi->spec_begin(prompt, kGenLen, 0);
        }
        int ids[2] = {0, 1};
        bool done[2] = {false, false};
        while (!done[0] || !done[1]) {
            int act[2]{};
            bool adone[2]{};
            int na = 0;
            for (int s = 0; s < 2; ++s) {
                if (!done[s]) act[na++] = ids[s];
            }
            multi->spec_step(act, na, adone);
            for (int i = 0; i < na; ++i) done[act[i]] = adone[i];
        }
        uint64_t stb0[5]{}, stb1[5]{};
        multi->select_slot(0);
        const auto b0 = multi->spec_finish(stb0);
        multi->select_slot(1);
        const auto b1 = multi->spec_finish(stb1);
        if (b0 != bf16_refs[0] || b1 != bf16_refs[1] || stb0[1] == 0u || stb1[1] == 0u) {
            std::printf("FAIL [muse15_sampled_batched] eq0=%d eq1=%d prop0=%llu prop1=%llu\n",
                        int(b0 == bf16_refs[0]), int(b1 == bf16_refs[1]),
                        (unsigned long long)stb0[1], (unsigned long long)stb1[1]);
            ++fails;
        }
    }

    // 2-GPU tensor-parallel sampled decoding (exercises allocate_tp() host top-16 buffers, plain + drafter).
    {
        const std::vector<int> devs2 = (gpu_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0, 0};
        auto tp_plain = make_muse_engine_gguf(tgt_g, "", 256u, "", "bf16", false, {}, devs2, true);
        auto tp_spec = make_muse_engine_gguf(tgt_g, "", 256u, dfl_dir.string(), "bf16", false, {}, devs2, true);
        const auto & sc = sampled_cfgs[0];
        auto run_tp = [&](tqllm::Engine & e, uint64_t * st) {
            e.set_sampling(sc.temp, sc.top_p, sc.top_k, sc.seed, sc.presence);
            e.set_penalties(sc.repeat, sc.frequency);
            e.set_ignore_eos(true);
            e.spec_begin(prompt, kGenLen, 0);
            while (e.spec_advance()) {}
            return e.spec_finish(st);
        };
        const auto s_tp_plain = run_tp(*tp_plain, nullptr);
        uint64_t st_tp[5]{};
        const auto s_tp_spec = run_tp(*tp_spec, st_tp);
        if (s_tp_spec != s_tp_plain || s_tp_spec.size() != kGenLen || st_tp[1] == 0u) {
            std::printf("FAIL [muse15_sampled_tp2] eq=%d len=%zu prop=%llu\n",
                        int(s_tp_spec == s_tp_plain), s_tp_spec.size(), (unsigned long long)st_tp[1]);
            ++fails;
        }
    }

    std::printf("case %-18s lin=%llu/%llu tree=%llu/%llu -> %s\n",
                "muse15_sampled_spec",
                (unsigned long long)total_acc_lin, (unsigned long long)total_prop_lin,
                (unsigned long long)total_acc_tree, (unsigned long long)total_prop_tree,
                fails == 0 ? "PASS" : "FAIL");
    fails += run_muse15_turn_reuse_case(dir, gpu_count);
    return fails;
}

}  // namespace tqllm
