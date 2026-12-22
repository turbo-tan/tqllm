// Split tree-verification and --draft-max GPU parity checks for Muse Glimmer 1.5 (#300).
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
uint16_t f32_to_f16_u16(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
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

int run_muse15_tree_verify_case(const std::filesystem::path & dir) {
    if (!tqllm::has_mma_m16n8()) {
        std::printf("case %-18s skipped (needs sm_80+)\n", "muse15_tree_verify");
        return 0;
    }
    int fails = 0;
    {
        uint8_t * dw = nullptr; __half2 * da = nullptr; __half * dx = nullptr; float * dv0 = nullptr, * dv1 = nullptr;
        uint32_t * di0 = nullptr, * di1 = nullptr; void * dscr = nullptr;
        cudaMalloc(&dw, 64 * 64); cudaMalloc(&da, 64 * 12); cudaMalloc(&dx, 128 * 2);
        cudaMalloc(&dv0, 16 * 4); cudaMalloc(&dv1, 16 * 4); cudaMalloc(&di0, 16 * 4); cudaMalloc(&di1, 16 * 4);
        cudaMalloc(&dscr, tqllm_cuda::u4h_topk16_scratch_bytes(1));
        std::vector<uint8_t> hw(4096), ha(64 * 12, 0x38u); std::vector<uint16_t> hx(128, f32_to_f16_u16(0.25f));
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = uint8_t((i * 37u + 11u) & 0x77u);
        for (int r = 0; r < 64; ++r) { const float g = 0.1f; std::memcpy(ha.data() + r * 12 + 8, &g, 4); }
        cudaMemcpy(dw, hw.data(), 4096, cudaMemcpyHostToDevice); cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), 256, cudaMemcpyHostToDevice);
        tqllm_cuda::nvf4_topk16(dw, da, dx, 64, 128, 1, dv0, di0, dscr, nullptr, false);
        tqllm_cuda::u4h_dense_tile(dw, 16, 64, 128, nullptr);
        tqllm_cuda::nvf4_topk16(dw, da, dx, 64, 128, 1, dv1, di1, dscr, nullptr, true);
        uint32_t hi0[16]{}, hi1[16]{};
        cudaMemcpy(hi0, di0, 64, cudaMemcpyDeviceToHost); cudaMemcpy(hi1, di1, 64, cudaMemcpyDeviceToHost);
        if (std::memcmp(hi0, hi1, 64) != 0) { std::puts("FAIL [nvf4_topk16_tiled]"); ++fails; }
        cudaFree(dw); cudaFree(da); cudaFree(dx); cudaFree(dv0); cudaFree(dv1); cudaFree(di0); cudaFree(di1); cudaFree(dscr);
    }
    if (tqllm::has_mma_m16n8()) {
        // Verify GQA=16 sparse tree_tile (base_pos=177, path={0,1,2,8,9,11,12}) is 100% bit-exact vs plain M=1.
        const int base_p = 177, n = 15, nh = 32, nkv = 2, hd = 128, qd = nh * hd, kd = nkv * hd, ctx = 256;
        const int deps[15] = {0, 1, 2, 1, 2, 3, 2, 3, 3, 4, 4, 5, 6, 4, 5};
        const int pars[15] = {-1, 0, 1, 0, 3, 4, 1, 6, 2, 8, 9, 9, 11, 8, 13};
        uint16_t anc_h[15]{}; anc_h[0] = 1u;
        for (int i = 1; i < n; ++i) anc_h[i] = anc_h[pars[i]] | uint16_t(1u << i);
        const int path[7] = {0, 1, 2, 8, 9, 11, 12};
        auto fill = [&](size_t sz, uint32_t sd, float s) {
            std::vector<uint16_t> out(sz); uint32_t x = sd * 2654435761u + 17u;
            for (size_t i = 0; i < sz; ++i) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; out[i] = f32_to_bf16_u16((float(x & 0xffffu) / 32768.0f - 1.0f) * s); }
            return out;
        };
        const auto hq = fill(size_t(n) * qd, 901, 0.3f), hk = fill(size_t(ctx) * kd, 902, 0.3f),
                   hv = fill(size_t(ctx) * kd, 903, 0.3f), hg = fill(size_t(n) * qd, 904, 0.4f);
        __nv_bfloat16 * dq = nullptr, * dkc = nullptr, * dvc = nullptr, * dg = nullptr, * ot = nullptr, * om = nullptr;
        float * dpart = nullptr; int * dpos = nullptr, * ddep = nullptr; uint16_t * danc = nullptr;
        cudaMalloc(&dq, hq.size() * 2u); cudaMalloc(&dkc, hk.size() * 2u); cudaMalloc(&dvc, hv.size() * 2u);
        cudaMalloc(&dg, hg.size() * 2u); cudaMalloc(&ot, hq.size() * 2u); cudaMalloc(&om, size_t(qd) * 2u);
        cudaMalloc(&dpart, size_t(n) * nh * size_t(mk::kAttnDecodeMaxSplits) * size_t(mk::kAttnDecodeSplitStride) * 4u);
        cudaMalloc(&dpos, 4); cudaMalloc(&ddep, sizeof(deps)); cudaMalloc(&danc, sizeof(anc_h));
        cudaMemcpy(dq, hq.data(), hq.size() * 2u, cudaMemcpyHostToDevice); cudaMemcpy(dkc, hk.data(), hk.size() * 2u, cudaMemcpyHostToDevice);
        cudaMemcpy(dvc, hv.data(), hv.size() * 2u, cudaMemcpyHostToDevice); cudaMemcpy(dg, hg.data(), hg.size() * 2u, cudaMemcpyHostToDevice);
        cudaMemcpy(ddep, deps, sizeof(deps), cudaMemcpyHostToDevice); cudaMemcpy(danc, anc_h, sizeof(anc_h), cudaMemcpyHostToDevice);
        cudaMemcpy(dpos, &base_p, 4, cudaMemcpyHostToDevice);
        const float sc = 1.0f / std::sqrt(float(hd));
        mk::attention_hd128_gated(dq, dkc, dvc, dg, size_t(qd), ot, dpart, dpos, n, 2048, nh, nkv, sc, 0, 0, mk::PrepOut::Bf16, nullptr, ddep, danc);
        for (int k = 0; k < 7; ++k) {
            const int node = path[k], dst_slot = base_p + k, src_slot = base_p + node;
            if (src_slot != dst_slot) {
                cudaMemcpy(dkc + size_t(dst_slot) * kd, dkc + size_t(src_slot) * kd, size_t(kd) * 2u, cudaMemcpyDeviceToDevice);
                cudaMemcpy(dvc + size_t(dst_slot) * kd, dvc + size_t(src_slot) * kd, size_t(kd) * 2u, cudaMemcpyDeviceToDevice);
            }
            cudaMemcpy(dpos, &dst_slot, 4, cudaMemcpyHostToDevice);
            mk::attention_hd128_gated(dq + size_t(node) * qd, dkc, dvc, dg + size_t(node) * qd, size_t(qd), om, dpart, dpos, 1, 2048, nh, nkv, sc, 0, 0, mk::PrepOut::Bf16, nullptr);
            std::vector<uint16_t> bt(size_t(qd), 0u), bm(size_t(qd), 0u);
            cudaMemcpy(bt.data(), ot + size_t(node) * qd, size_t(qd) * 2u, cudaMemcpyDeviceToHost);
            cudaMemcpy(bm.data(), om, size_t(qd) * 2u, cudaMemcpyDeviceToHost);
            if (bt != bm) { std::printf("FAIL [muse15_tree_tile_177_exact] k=%d node=%d\n", k, node); ++fails; }
        }
        cudaFree(dq); cudaFree(dkc); cudaFree(dvc); cudaFree(dg); cudaFree(ot); cudaFree(om);
        cudaFree(dpart); cudaFree(dpos); cudaFree(ddep); cudaFree(danc);
    }
    const auto fq4_dir = dir / "muse15_fq4_hf";
    const auto dfl_dir = dir / "muse15_fq4_dflash_hf";
    if (!std::filesystem::exists(fq4_dir / "model.safetensors")) {
        std::puts("FAIL [muse15_tree_verify] missing fq4 fixture");
        return 1;
    }
    const GgufFile fq4_g = gguf_open(fq4_dir.string());
    const size_t V = 64u;
    const std::vector<uint32_t> prefix = {2u, 5u, 9u, 14u, 21u, 33u};
    // 10-node tree: root=0, (1,2) d=1, (3,4)<-1 & (5,6)<-2 d=2, (7)<-3 & (8)<-5 & (9)<-6 d=3.
    const int n_tree = 10;
    const int toks[10] = {7, 12, 18, 25, 31, 41, 44, 50, 52, 55};
    const int pars[10] = {-1, 0, 0, 1, 1, 2, 2, 3, 5, 6};
    const int deps[10] = {0, 1, 1, 2, 2, 2, 2, 3, 3, 3};
    uint16_t anc[10]{};
    anc[0] = 1u;
    for (int i = 1; i < n_tree; ++i) {
        anc[i] = anc[pars[i]] | uint16_t(1u << i);
    }

    const char * kv_fmts[3] = {"bf16", "q8_0", "q4_0"};
    float worst_tree_diff = 0.0f;
    for (const char * kv : kv_fmts) {
        auto eng_ptr = make_muse_engine_gguf(fq4_g, "", 256u, "", kv);
        auto & eng = dynamic_cast<muse_detail::MuseEngine &>(*eng_ptr);
        for (size_t i = 0; i < prefix.size(); ++i) {
            eng.step(prefix[i], uint32_t(i), false, nullptr);
        }
        uint32_t tree_next[16]{};
        eng.verify_tree(toks, deps, anc, n_tree, uint32_t(prefix.size()), tree_next);
        std::vector<float> tree_logits(size_t(n_tree) * V);
        if (cudaMemcpy(tree_logits.data(), eng.verify_logits(), tree_logits.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }

        // Branch A (nodes 0, 1, 3, 7) and Branch B (nodes 0, 2, 5, 8) checked against plain M=1 step().
        const int branches[2][4] = {{0, 1, 3, 7}, {0, 2, 5, 8}};
        for (int b = 0; b < 2; ++b) {
            auto ref_ptr = make_muse_engine_gguf(fq4_g, "", 256u, "", kv);
            for (size_t i = 0; i < prefix.size(); ++i) {
                ref_ptr->step(prefix[i], uint32_t(i), false, nullptr);
            }
            for (int d = 0; d < 4; ++d) {
                const int node = branches[b][d];
                const uint32_t rt = ref_ptr->step(uint32_t(toks[node]), uint32_t(prefix.size() + size_t(d)), true, nullptr);
                std::vector<float> rl(V);
                if (cudaMemcpy(rl.data(), ref_ptr->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return fails + 1;
                }
                for (size_t v = 0; v < V; ++v) {
                    worst_tree_diff = std::max(worst_tree_diff, std::fabs(tree_logits[size_t(node) * V + v] - rl[v]));
                }
                if (tree_next[node] != rt) {
                    std::printf("FAIL [muse15_tree_verify:%s] branch=%d node=%d next=%u ref=%u\n",
                                kv, b, node, tree_next[node], rt);
                    ++fails;
                }
            }
        }

        // Compact KV along non-identity branch B ({0, 2, 5, 8}), then verify a follow-up step matches plain M=1.
        const int compact_path[4] = {0, 2, 5, 8};
        eng.compact_tree_state(0, uint32_t(prefix.size()), compact_path, 4, false);
        const uint32_t follow_tok = 19u;
        const uint32_t got_follow = eng.step(follow_tok, uint32_t(prefix.size() + 4u), true, nullptr);
        std::vector<float> got_lg(V);
        if (cudaMemcpy(got_lg.data(), eng.logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        auto ref_follow = make_muse_engine_gguf(fq4_g, "", 256u, "", kv);
        for (size_t i = 0; i < prefix.size(); ++i) {
            ref_follow->step(prefix[i], uint32_t(i), false, nullptr);
        }
        for (int d = 0; d < 4; ++d) {
            ref_follow->step(uint32_t(toks[compact_path[d]]), uint32_t(prefix.size() + size_t(d)), false, nullptr);
        }
        const uint32_t exp_follow = ref_follow->step(follow_tok, uint32_t(prefix.size() + 4u), true, nullptr);
        std::vector<float> exp_lg(V);
        if (cudaMemcpy(exp_lg.data(), ref_follow->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        for (size_t v = 0; v < V; ++v) {
            worst_tree_diff = std::max(worst_tree_diff, std::fabs(got_lg[v] - exp_lg[v]));
        }
        if (got_follow != exp_follow) {
            std::printf("FAIL [muse15_tree_compact:%s] follow=%u exp=%u\n", kv, got_follow, exp_follow);
            ++fails;
        }
    }

    // Exercise --draft-max override (draft_max=3 vs auto=0) and --no-tree disablement end-to-end with DFlash2 drafter.
    auto spec_cap = make_muse_engine_gguf(fq4_g, "", 256u, dfl_dir.string());
    auto plain_ref = make_muse_engine_gguf(fq4_g, "", 256u);
    auto run_req = [](tqllm::Engine & e, int dmax, uint64_t * st) {
        e.set_ignore_eos(true);
        e.spec_begin({1u, 4u, 7u, 11u}, 24u, dmax);
        while (e.spec_advance()) {}
        return e.spec_finish(st);
    };
    uint64_t st3[5]{};
    const auto out_plain = run_req(*plain_ref, 0, nullptr);
    const auto out_dmax3 = run_req(*spec_cap, 3, st3);
    if (out_dmax3 != out_plain || st3[0] == 0u || st3[1] > 3u * st3[0]) {
        std::printf("FAIL [muse15_draft_max_cap] eq=%d steps=%llu prop=%llu\n",
                    int(out_dmax3 == out_plain), (unsigned long long)st3[0], (unsigned long long)st3[1]);
        ++fails;
    }
    spec_cap->set_tree(false);
    uint64_t st_notree[5]{};
    const auto out_notree = run_req(*spec_cap, 0, st_notree);
    if (out_notree != out_plain) {
        std::puts("FAIL [muse15_set_tree_false]");
        ++fails;
    }

    std::printf("case %-18s worst_diff=%.8f draft_max3_prop=%llu/%llu -> %s\n",
                "muse15_tree_verify", worst_tree_diff, (unsigned long long)st3[2], (unsigned long long)st3[1],
                (fails == 0 && worst_tree_diff <= 1e-4f) ? "PASS" : "FAIL");
    return fails;
}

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
    return fails;
}

}  // namespace tqllm
