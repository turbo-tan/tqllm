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

int run_muse15_volta_splitk_tile_case() {
    int cur_dev = 0, maj = 0, min = 0;
    cudaGetDevice(&cur_dev);
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, cur_dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, cur_dev);
    const bool is_sm70 = (maj == 7 && min == 0);

    // Context > 1024 crossing key positions 24/25 and 32 (both SWA window=1025 where k_min moves
    // from 23 -> 24 -> 25 -> 32, and global window=0 past tile 32). On sm_70 this triggers
    // muse_attn_decode_tc_volta_split_hd128_k and fails on non-BN-aligned split ranges.
    constexpr int nh = 32, nkv = 2, hd = 128, n_tok = 10, pos0 = 1047;
    constexpr int seq_total = pos0 + n_tok;  // 1057
    const float scale = 1.0f / std::sqrt(float(hd));

    auto fill_bf16 = [](size_t n, uint32_t seed) {
        std::vector<uint16_t> h(n);
        uint32_t x = seed * 2654435761u + 17u;
        for (size_t i = 0; i < n; ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            const float v = (float(int32_t(x >> 8) % 2001) - 1000.0f) * 2.5e-4f;
            h[i] = f32_to_bf16_u16(v);
        }
        return h;
    };

    const auto h_q = fill_bf16(size_t(n_tok) * nh * hd, 901u);
    const auto h_g = fill_bf16(size_t(n_tok) * nh * hd, 902u);
    const auto h_k = fill_bf16(size_t(seq_total) * nkv * hd, 903u);
    const auto h_v = fill_bf16(size_t(seq_total) * nkv * hd, 904u);

    __nv_bfloat16 * dq = nullptr, * dg = nullptr, * dk = nullptr, * dv = nullptr;
    __nv_bfloat16 * out_v = nullptr, * out_m1 = nullptr;
    float * dpart = nullptr;
    int * dpos = nullptr;
    cudaMalloc(&dq, h_q.size() * sizeof(uint16_t));
    cudaMalloc(&dg, h_g.size() * sizeof(uint16_t));
    cudaMalloc(&dk, h_k.size() * sizeof(uint16_t));
    cudaMalloc(&dv, h_v.size() * sizeof(uint16_t));
    cudaMalloc(&out_v, h_q.size() * sizeof(uint16_t));
    cudaMalloc(&out_m1, h_q.size() * sizeof(uint16_t));
    cudaMalloc(&dpart, size_t(n_tok) * nh * size_t(mk::kAttnDecodeMaxSplits) * size_t(mk::kAttnDecodeSplitStride) * sizeof(float));
    cudaMalloc(&dpos, sizeof(int));

    cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dg, h_g.data(), h_g.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dk, h_k.data(), h_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dv, h_v.data(), h_v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    int fails = 0;
    float worst = 0.0f;
    for (int window : {1025, 0}) {
        const int ring = (window > 0) ? window : 0;
        const int batch_seq = seq_total;
        cudaMemcpy(dpos, &pos0, sizeof(int), cudaMemcpyHostToDevice);
        mk::attention_hd128_gated(dq, dk, dv, dg, size_t(nh) * hd, out_v, dpart, dpos,
                                  n_tok, batch_seq, nh, nkv, scale, window, ring, mk::PrepOut::Bf16, nullptr);
        for (int t = 0; t < n_tok; ++t) {
            const int pt = pos0 + t;
            const int step_seq = (window > 0) ? (pt + 1) : batch_seq;
            cudaMemcpy(dpos, &pt, sizeof(int), cudaMemcpyHostToDevice);
            mk::attention_hd128_gated(dq + size_t(t) * nh * hd, dk, dv,
                                      dg + size_t(t) * nh * hd, size_t(nh) * hd,
                                      out_m1 + size_t(t) * nh * hd, dpart, dpos,
                                      1, step_seq, nh, nkv, scale, window, ring, mk::PrepOut::Bf16, nullptr);
        }
        std::vector<uint16_t> hv(h_q.size()), hm(h_q.size());
        cudaMemcpy(hv.data(), out_v, hv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(hm.data(), out_m1, hm.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        float w_case = 0.0f;
        for (size_t i = 0; i < hv.size(); ++i) {
            uint32_t uv = uint32_t(hv[i]) << 16, um = uint32_t(hm[i]) << 16;
            float fv = 0.0f, fm = 0.0f;
            std::memcpy(&fv, &uv, 4);
            std::memcpy(&fm, &um, 4);
            w_case = std::max(w_case, std::fabs(fv - fm));
        }
        worst = std::max(worst, w_case);
        const float tol = is_sm70 ? 0.0f : 2e-2f;
        if (w_case > tol) {
            std::printf("FAIL [muse15_volta_splitk_tile w=%d] diff=%.9f tol=%.6f\n", window, w_case, tol);
            ++fails;
        }
    }

    cudaFree(dq); cudaFree(dg); cudaFree(dk); cudaFree(dv);
    cudaFree(out_v); cudaFree(out_m1); cudaFree(dpart); cudaFree(dpos);
    std::printf("case %-18s worst_diff=%.9f -> %s\n", "muse15_volta_tile", worst, fails ? "FAIL" : "PASS");
    return fails;
}

}  // namespace tqllm
