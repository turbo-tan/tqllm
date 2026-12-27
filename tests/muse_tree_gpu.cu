// Split tree-verification and --draft-max GPU parity checks for Muse Glimmer 1.5 (#300).
#include "device_caps.hpp"
#include "formats/weight/quant_kernels.cuh"
#include "muse_engine.hpp"
#include "muse_kernels.cuh"
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"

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
#include <stdexcept>
#include <string>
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
std::vector<float> det_vals_tree(size_t n, uint32_t seed, float scale) {
    std::vector<float> out(n);
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        const float u = float(x & 0xffffu) / 32768.0f - 1.0f;
        out[i] = u * scale;
    }
    return out;
}
std::vector<char> encode_bf16_tree(const std::vector<float> & v) {
    std::vector<char> out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t u = f32_to_bf16_u16(v[i]);
        std::memcpy(out.data() + i * 2u, &u, 2);
    }
    return out;
}
void write_st_items_tree(
    const std::filesystem::path & path,
    const std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> & items) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto & [name, dtype, shape, bytes] = items[i];
        if (i) hdr += ",";
        hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t d = 0; d < shape.size(); ++d) {
            if (d) hdr += ",";
            hdr += std::to_string(shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes.size()) + "]}";
        off += bytes.size();
    }
    hdr += "}";
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&hlen), 8);
    out.write(hdr.data(), std::streamsize(hdr.size()));
    for (const auto & [name, dtype, shape, bytes] : items) {
        (void) name; (void) dtype; (void) shape;
        if (!bytes.empty()) out.write(bytes.data(), std::streamsize(bytes.size()));
    }
    out.flush();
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
    const std::vector<uint32_t> base_p = {1u, 4u, 7u, 11u};
    auto run_req = [](tqllm::Engine & e, const std::vector<uint32_t> & p, int dmax, uint64_t * st) {
        e.set_ignore_eos(true);
        e.spec_begin(p, 24u, dmax);
        while (e.spec_advance()) {}
        return e.spec_finish(st);
    };
    uint64_t st3[5]{};
    const auto out_plain = run_req(*plain_ref, base_p, 0, nullptr);
    const auto out_dmax3 = run_req(*spec_cap, base_p, 3, st3);
    if (out_dmax3 != out_plain || st3[0] == 0u || st3[1] > 3u * st3[0]) {
        std::printf("FAIL [muse15_draft_max_cap] eq=%d steps=%llu prop=%llu\n",
                    int(out_dmax3 == out_plain), (unsigned long long)st3[0], (unsigned long long)st3[1]);
        ++fails;
    }
    // Exercise non-bucket --draft-max=4 and adaptive tree sizing across BN=32 tile boundaries.
    uint64_t st4[5]{};
    const auto out_dmax4 = run_req(*spec_cap, base_p, 4, st4);
    if (out_dmax4 != out_plain || st4[0] == 0u || st4[1] > 4u * st4[0]) {
        std::printf("FAIL [muse15_draft_max_cap4] eq=%d steps=%llu prop=%llu\n",
                    int(out_dmax4 == out_plain), (unsigned long long)st4[0], (unsigned long long)st4[1]);
        ++fails;
    }
    for (int plen : {24, 27, 29}) {
        std::vector<uint32_t> p(static_cast<size_t>(plen));
        for (int i = 0; i < plen; ++i) p[size_t(i)] = uint32_t(1 + (i * 7) % 60);
        const auto ref_b = run_req(*plain_ref, p, 0, nullptr);
        uint64_t st_b[5]{};
        const auto got_b = run_req(*spec_cap, p, 0, st_b);
        if (got_b != ref_b || st_b[1] == 0u) {
            std::printf("FAIL [muse15_tree_tile_boundary:%d] eq=%d prop=%llu\n",
                        plen, int(got_b == ref_b), (unsigned long long)st_b[1]);
            ++fails;
        }
    }
    // Images beside a drafter (16 GB card): in the middle of an answer an image asks for more memory than is free, or a draft
    // finds none. The drafter's memory is given back, that answer and the next one are the plain ones.
    for (const bool image : {true, false}) {
        auto eng = make_muse_engine_gguf(fq4_g, "", 256u, dfl_dir.string(), {}, false, {}, {}, false, 1, -1, 0, /*image_bytes=*/1);
        auto & me = *static_cast<tqllm::muse_detail::MuseEngine *>(eng.get());
        bool drafted = me.has_drafter() && me.memory_loans(), more = true;
        me.set_ignore_eos(true);
        me.spec_begin(base_p, 24u, 3);
        for (int i = 0; i < 3 && more; ++i) more = me.spec_advance();
        drafted = drafted && more && me.lend_device_memory(1) == 0 && me.has_drafter();
        if (image) {
            me.lend_device_memory(SIZE_MAX);
        } else {
            me.drafter_->invalidate_graphs();
            me.drafter_->set_embed_dev([](int, const uint32_t *, int, __nv_bfloat16 *, cudaStream_t) {
                throw std::runtime_error("out of memory");
            });
        }
        while (more) more = me.spec_advance();
        const auto cut = me.spec_finish(nullptr);
        const auto next = run_req(me, base_p, 0, nullptr);
        const bool ok = drafted && !me.has_drafter() && cut == out_plain && next == out_plain;
        std::printf("case %-18s drafted=%d released=%d same=%d next=%d -> %s\n", image ? "drafter_for_image" : "drafter_no_memory",
                    int(drafted), int(!me.has_drafter()), int(cut == out_plain), int(next == out_plain), ok ? "PASS" : "FAIL");
        fails += !ok;
    }
    // A chat grows on a full card (Muse TQX_M, 16 GB): its K/V gets the drafter's memory in the middle of the answer, the answer is
    // the plain one, and the next short chat has drafts again.
    {
        static size_t room;
        const auto measured = tqllm::card_room;
        room = SIZE_MAX;
        tqllm::card_room = [] { return room; };
        auto eng = make_muse_engine_gguf(fq4_g, "", 16384u, dfl_dir.string());
        auto plain = make_muse_engine_gguf(fq4_g, "", 16384u);
        auto & me = *static_cast<tqllm::muse_detail::MuseEngine *>(eng.get());
        std::vector<uint32_t> p(7930);  // 8,192 positions are mapped; the step to 7,936 needs the next 8,192
        for (size_t i = 0; i < p.size(); ++i) p[i] = uint32_t(1 + (i * 7) % 60);
        const auto ref = run_req(*plain, p, 0, nullptr);
        const auto ref_short = run_req(*plain, base_p, 0, nullptr);
        std::vector<uint32_t> first(p.begin(), p.begin() + 7912);
        const auto ref_first = run_req(*plain, first, 0, nullptr);
        me.set_ignore_eos(true);
        me.spec_begin(first, 24u, 0);
        bool more = me.spec_advance();
        const bool had = me.has_drafter();
        size_t planes = 0, mapped = 0;
        for (const auto & k : me.slot_[0].kc)
            if (k.is_vmm()) { ++planes; mapped += k.mapped_bytes(); }
        const bool step = planes == 0 || mapped <= planes * (size_t(4) << 20);  // 8,192 positions of 512 bytes, not 65,536
        room = 0;
        while (more) more = me.spec_advance();
        const auto cut = me.spec_finish(nullptr);
        const bool parked = !me.has_drafter() && me.parked_bytes_ > 0;
        const auto whole = run_req(me, p, 0, nullptr);
        const bool still = !me.has_drafter();
        room = SIZE_MAX;
        uint64_t n[5]{};
        const auto next = run_req(me, base_p, 0, n);
        const bool back = me.has_drafter() && n[1] > 0;
        // an error of an earlier call is not the step's
        bool old = false;
        plain->spec_begin(base_p, 24u, 0);
        (void) cudaSetDevice(9999);
        try { while (plain->spec_advance()) {} old = plain->spec_finish(nullptr) == ref_short; } catch (const std::exception & e) { std::printf("threw: %s\n", e.what()); }
        const bool ok = had && step && parked && still && back && cut == ref_first && whole == ref && next == ref_short && old;
        std::printf("case %-18s had=%d step=%d parked=%d still=%d back=%d same=%d/%d/%d old=%d -> %s\n", "drafter_for_kv", int(had), int(step), int(parked),
                    int(still), int(back), int(cut == ref_first), int(whole == ref), int(next == ref_short), int(old), ok ? "PASS" : "FAIL");
        fails += !ok;
        tqllm::card_room = measured;
    }
    if (spec_cap->memory_loans()) { std::printf("FAIL [drafter_loan] an engine without images lends its drafter\n"); ++fails; }
    // Verify Dflash2Drafter::draft_tree_candidates and legacy draft_tree preserve budget > block-1 (B=8, budget=15).
    {
        auto & me = *static_cast<tqllm::muse_detail::MuseEngine *>(spec_cap.get());
        me.set_ignore_eos(true);
        me.spec_begin(base_p, 4u, 0);
        const auto cand = me.drafter_->draft_tree_candidates(
            me.slot_[0].gen.tok, me.slot_[0].gen.pos, 15, me.dfl_embed(), me.dfl_head(), 0.65f, 0.0f, true);
        std::vector<int> lt, lp, ld;
        me.drafter_->draft_tree(me.slot_[0].gen.tok, me.slot_[0].gen.pos, 15, me.dfl_embed(), me.dfl_head(),
                                lt, lp, ld, 0.65f, 0.0f);
        (void) me.spec_finish(nullptr);
        if (cand.n != 16 || cand.chain_n != 8 || int(lt.size()) != 16) {
            std::printf("FAIL [muse15_b8_budget15] cand.n=%d chain_n=%d legacy=%zu\n",
                        cand.n, cand.chain_n, lt.size());
            ++fails;
        }
    }
    spec_cap->set_tree(false);
    uint64_t st_notree[5]{};
    const auto out_notree = run_req(*spec_cap, base_p, 0, st_notree);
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

int run_muse15_bf16_np4_batch_cap_case(const std::filesystem::path & dir) {
    int fails = 0;
    const auto bf_dir = dir / "muse15_bf16_np4_hf";
    const auto dfl_dir = dir / "muse15_bf16_dflash2_hf";
    std::filesystem::create_directories(bf_dir);
    std::filesystem::create_directories(dfl_dir);

    const uint64_t L = 4, H = 256, NH = 32, NKV = 2, HD = 128, FF = 256;
    const uint64_t QD = NH * HD, KD = NKV * HD, V = 64;
    const uint64_t DFL_QD = 4u * HD;

    auto build_st = [&](const std::filesystem::path & dst_dir, const char * cfg_str, bool is_drafter) {
        { std::ofstream cfg(dst_dir / "config.json"); cfg << cfg_str; }
        std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> st;
        auto add_bf16_sh = [&](const std::string & nm, std::vector<uint64_t> sh, uint32_t seed, float sc) {
            uint64_t n = 1;
            for (auto d : sh) n *= d;
            st.emplace_back(nm, "BF16", std::move(sh), encode_bf16_tree(det_vals_tree(n, seed, sc)));
        };
        auto add_const_bf16 = [&](const std::string & nm, std::vector<uint64_t> sh, float v) {
            uint64_t n = 1;
            for (auto d : sh) n *= d;
            st.emplace_back(nm, "BF16", std::move(sh), encode_bf16_tree(std::vector<float>(n, v)));
        };
        if (!is_drafter) {
            std::ofstream tj(dst_dir / "tokenizer.json");
            tj << R"({"version":"1.0","added_tokens":[{"id":62,"content":"<|eom|>","special":true},{"id":63,"content":"<|eot|>","special":true}],"post_processor":null,"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})";
            std::ofstream tc(dst_dir / "tokenizer_config.json");
            tc << R"({"add_bos_token":null,"bos_token":"a","eos_token":"b"})";
            const std::string P = "model.language_model.";
            add_bf16_sh(P + "embed_tokens.weight", {V, H}, 811, 0.35f);
            add_const_bf16(P + "norm.weight", {H}, 1.0f);
            add_bf16_sh("lm_head.weight", {V, H}, 812, 0.25f);
            for (uint64_t l = 0; l < L; ++l) {
                const std::string s = P + "layers." + std::to_string(l) + ".";
                const uint32_t b = 820u + uint32_t(l) * 20u;
                add_const_bf16(s + "input_layernorm.weight", {H}, 0.05f);
                add_const_bf16(s + "post_attention_layernorm.weight", {H}, -0.05f);
                add_const_bf16(s + "pre_feedforward_layernorm.weight", {H}, 0.0f);
                add_const_bf16(s + "post_feedforward_layernorm.weight", {H}, -0.1f);
                add_bf16_sh(s + "self_attn.q_proj.weight", {QD, H}, b + 1, 0.05f);
                add_bf16_sh(s + "self_attn.k_proj.weight", {KD, H}, b + 2, 0.05f);
                add_bf16_sh(s + "self_attn.v_proj.weight", {KD, H}, b + 3, 0.05f);
                add_bf16_sh(s + "self_attn.gate_proj.weight", {QD, H}, b + 4, 0.05f);
                add_bf16_sh(s + "self_attn.o_proj.weight", {H, QD}, b + 5, 0.05f);
                add_bf16_sh(s + "mlp.gate_proj.weight", {FF, H}, b + 6, 0.05f);
                add_bf16_sh(s + "mlp.up_proj.weight", {FF, H}, b + 7, 0.05f);
                add_bf16_sh(s + "mlp.down_proj.weight", {H, FF}, b + 8, 0.05f);
            }
        } else {
            add_bf16_sh("fc.weight", {H, 2u * H}, 901, 0.05f);
            add_const_bf16("hidden_norm.weight", {H}, 1.0f);
            add_const_bf16("norm.weight", {H}, 1.0f);
            add_bf16_sh("candidate_selector.hidden_projection.weight", {H, H}, 902, 0.05f);
            add_bf16_sh("candidate_selector.predecessor_codebook", {V, H}, 903, 0.05f);
            add_bf16_sh("candidate_selector.successor_codebook", {V, H}, 904, 0.05f);
            for (uint64_t l = 0; l < 2u; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const uint32_t b = 950u + uint32_t(l) * 20u;
                add_const_bf16(p + "input_layernorm.weight", {H}, 1.0f);
                add_const_bf16(p + "post_attention_layernorm.weight", {H}, 1.0f);
                add_const_bf16(p + "self_attn.q_norm.weight", {HD}, 1.0f);
                add_const_bf16(p + "self_attn.k_norm.weight", {HD}, 1.0f);
                add_const_bf16(p + "attention_conv.base_kernel", {2, 2, H}, 0.25f);
                add_const_bf16(p + "mlp_conv.base_kernel", {2, 2, H}, 0.25f);
                add_bf16_sh(p + "attention_conv.kernel_projection.weight", {64, H}, b + 1, 0.05f);
                add_bf16_sh(p + "mlp_conv.kernel_projection.weight", {64, H}, b + 2, 0.05f);
                add_bf16_sh(p + "self_attn.q_proj.weight", {DFL_QD, H}, b + 3, 0.05f);
                add_bf16_sh(p + "self_attn.k_proj.weight", {KD, H}, b + 4, 0.05f);
                add_bf16_sh(p + "self_attn.v_proj.weight", {KD, H}, b + 5, 0.05f);
                add_bf16_sh(p + "self_attn.o_proj.weight", {H, DFL_QD}, b + 6, 0.05f);
                add_bf16_sh(p + "mlp.gate_proj.weight", {FF, H}, b + 7, 0.05f);
                add_bf16_sh(p + "mlp.up_proj.weight", {FF, H}, b + 8, 0.05f);
                add_bf16_sh(p + "mlp.down_proj.weight", {H, FF}, b + 9, 0.05f);
            }
        }
        write_st_items_tree(dst_dir / "model.safetensors", st);
    };

    build_st(bf_dir,
        R"({"architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{"num_hidden_layers":4,"vocab_size":64,"max_position_embeddings":512,"hidden_size":256,"intermediate_size":256,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,"sliding_window":128,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],"layer_rope_theta":{"sliding_attention":500000.0,"full_attention":0},"qk_scale_factor":3.87,"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}})",
        false);
    build_st(dfl_dir,
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-5,"vocab_size":64,"sliding_window":128,"rope_parameters":{"rope_theta":500000.0},"dflash_config":{"block_size":16,"mask_token_id":60,"target_layer_ids":[1,3],"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}})",
        true);

    const std::vector<std::vector<uint32_t>> prompts4 = {
        {1u, 4u, 9u, 15u, 23u, 31u, 42u},
        {2u, 7u, 13u, 19u, 28u, 37u, 44u, 51u, 55u},
        {3u, 8u, 14u, 21u, 33u, 45u, 56u, 58u, 12u, 26u, 39u},
        {5u, 11u, 17u, 25u, 34u, 48u, 59u, 10u, 20u, 30u}
    };
    const uint32_t n_gen = 16u;
    const GgufFile bf_g = gguf_open(bf_dir.string());
    auto solo_plain = make_muse_engine_gguf(bf_g, "", 512u);
    std::vector<std::vector<uint32_t>> ref_plain(4);
    for (int s = 0; s < 4; ++s) {
        solo_plain->set_ignore_eos(true);
        solo_plain->spec_begin(prompts4[size_t(s)], n_gen, 0);
        while (solo_plain->spec_advance()) {}
        ref_plain[size_t(s)] = solo_plain->spec_finish(nullptr);
    }

    auto multi_spec = make_muse_engine_gguf(bf_g, "", 512u, dfl_dir.string(), "bf16", false, {}, {}, false, /*slots=*/4);
    for (int s = 0; s < 4; ++s) {
        multi_spec->select_slot(s);
        multi_spec->set_ignore_eos(true);
        multi_spec->spec_begin(prompts4[size_t(s)], n_gen, 0);
    }
    bool slot_done[4] = {false, false, false, false};
    for (int iter = 0; iter < 64; ++iter) {
        int ids[4]{}, n_live = 0;
        for (int s = 0; s < 4; ++s) {
            if (!slot_done[s]) ids[n_live++] = s;
        }
        if (n_live == 0) break;
        bool step_done[4]{};
        multi_spec->spec_step(ids, n_live, step_done);
        for (int i = 0; i < n_live; ++i) {
            slot_done[ids[i]] = step_done[i];
        }
    }
    int multi_mis = 0;
    uint64_t total_steps = 0, total_proposed = 0;
    for (int s = 0; s < 4; ++s) {
        uint64_t stats[5]{};
        multi_spec->select_slot(s);
        const auto out_s = multi_spec->spec_finish(stats);
        if (out_s != ref_plain[size_t(s)]) ++multi_mis;
        total_steps += stats[0];
        total_proposed += stats[1];
        multi_spec->spec_abort(s);
    }
    if (multi_mis != 0 || total_steps == 0 || total_proposed > total_steps * 6u) {
        std::printf("FAIL [muse15_bf16_np4_cap] multi_mis=%d steps=%llu proposed=%llu\n",
                    multi_mis, static_cast<unsigned long long>(total_steps),
                    static_cast<unsigned long long>(total_proposed));
        ++fails;
    }
    std::printf("case %-18s np4_exact=%d avg_drafts=%.2f -> %s\n",
                "muse15_bf16_np4_cap", int(multi_mis == 0),
                total_steps ? double(total_proposed) / double(total_steps) : 0.0,
                fails ? "FAIL" : "PASS");
    return fails;
}

int run_muse15_embed_host_case(const std::filesystem::path & dir, int dev_count) {
    int fails = 0;
    const uint64_t H = 256, FF = 256, V = 64, HD = 128, NH = 32, NKV = 2, QD = NH * HD, KD = NKV * HD;
    const uint64_t DFL_QD = 4u * HD;
    const std::filesystem::path bf_dir = dir / "muse15_embhost_bf16";
    const std::filesystem::path f32_dir = dir / "muse15_embhost_f32";
    const std::filesystem::path dfl_dir = dir / "muse15_embhost_dfl";
    std::filesystem::create_directories(bf_dir);
    std::filesystem::create_directories(f32_dir);
    std::filesystem::create_directories(dfl_dir);

    auto write_text_file = [](const std::filesystem::path & p, const std::string & s) {
        std::ofstream o(p);
        o << s;
    };
    auto encode_f32_vec = [](const std::vector<float> & v) {
        std::vector<char> out(v.size() * sizeof(float));
        std::memcpy(out.data(), v.data(), out.size());
        return out;
    };

    auto build_model = [&](const std::filesystem::path & dst, const std::string & cfg_json,
                           bool is_dfl, bool f32_embed) {
        write_text_file(dst / "config.json", cfg_json);
        std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> st;
        auto add_bf16 = [&](const std::string & name, std::vector<uint64_t> sh, uint32_t seed, float scale) {
            size_t n = 1;
            for (uint64_t d : sh) n *= size_t(d);
            st.emplace_back(name, "BF16", std::move(sh), encode_bf16_tree(det_vals_tree(n, seed, scale)));
        };
        auto add_const_bf16 = [&](const std::string & name, std::vector<uint64_t> sh, float val) {
            size_t n = 1;
            for (uint64_t d : sh) n *= size_t(d);
            st.emplace_back(name, "BF16", std::move(sh), encode_bf16_tree(std::vector<float>(n, val)));
        };
        if (!is_dfl) {
            write_text_file(dst / "tokenizer.json",
                R"({"version":"1.0","added_tokens":[{"id":62,"content":"<|eom|>","special":true},{"id":63,"content":"<|eot|>","special":true}],"post_processor":null,"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})");
            write_text_file(dst / "tokenizer_config.json", R"({"add_bos_token":null,"bos_token":"a","eos_token":"b"})");
            const std::string P = "model.language_model.";
            if (f32_embed) {
                st.emplace_back(P + "embed_tokens.weight", "F32", std::vector<uint64_t>{V, H},
                                encode_f32_vec(det_vals_tree(size_t(V * H), 1701u, 0.35f)));
            } else {
                add_bf16(P + "embed_tokens.weight", {V, H}, 1701u, 0.35f);
            }
            add_bf16("lm_head.weight", {V, H}, 1702u, 0.2f);
            add_const_bf16(P + "norm.weight", {H}, 1.0f);
            for (uint64_t l = 0; l < 4u; ++l) {
                const std::string p = P + "layers." + std::to_string(l) + ".";
                const uint32_t b = 1710u + uint32_t(l) * 20u;
                add_const_bf16(p + "input_layernorm.weight", {H}, 1.0f);
                add_const_bf16(p + "post_attention_layernorm.weight", {H}, 1.0f);
                add_const_bf16(p + "pre_feedforward_layernorm.weight", {H}, 1.0f);
                add_const_bf16(p + "post_feedforward_layernorm.weight", {H}, 1.0f);
                add_const_bf16(p + "self_attn.q_norm.weight", {HD}, 3.87f);
                add_const_bf16(p + "self_attn.k_norm.weight", {HD}, 1.0f);
                add_bf16(p + "self_attn.q_proj.weight", {QD, H}, b + 1u, 0.08f);
                add_bf16(p + "self_attn.k_proj.weight", {KD, H}, b + 2u, 0.08f);
                add_bf16(p + "self_attn.v_proj.weight", {KD, H}, b + 3u, 0.08f);
                add_bf16(p + "self_attn.gate_proj.weight", {QD, H}, b + 4u, 0.08f);
                add_bf16(p + "self_attn.o_proj.weight", {H, QD}, b + 5u, 0.08f);
                add_bf16(p + "mlp.gate_proj.weight", {FF, H}, b + 6u, 0.08f);
                add_bf16(p + "mlp.up_proj.weight", {FF, H}, b + 7u, 0.08f);
                add_bf16(p + "mlp.down_proj.weight", {H, FF}, b + 8u, 0.08f);
            }
        } else {
            add_bf16("fc.weight", {H, 2u * H}, 1801u, 0.05f);
            add_const_bf16("hidden_norm.weight", {H}, 1.0f);
            add_const_bf16("norm.weight", {H}, 1.0f);
            add_bf16("candidate_selector.hidden_projection.weight", {H, H}, 1802u, 0.05f);
            add_bf16("candidate_selector.predecessor_codebook", {V, H}, 1803u, 0.05f);
            add_bf16("candidate_selector.successor_codebook", {V, H}, 1804u, 0.05f);
            for (uint64_t l = 0; l < 2u; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const uint32_t b = 1850u + uint32_t(l) * 20u;
                add_const_bf16(p + "input_layernorm.weight", {H}, 1.0f);
                add_const_bf16(p + "post_attention_layernorm.weight", {H}, 1.0f);
                add_const_bf16(p + "self_attn.q_norm.weight", {HD}, 1.0f);
                add_const_bf16(p + "self_attn.k_norm.weight", {HD}, 1.0f);
                add_const_bf16(p + "attention_conv.base_kernel", {2, 2, H}, 0.25f);
                add_const_bf16(p + "mlp_conv.base_kernel", {2, 2, H}, 0.25f);
                add_bf16(p + "attention_conv.kernel_projection.weight", {64, H}, b + 1u, 0.05f);
                add_bf16(p + "mlp_conv.kernel_projection.weight", {64, H}, b + 2u, 0.05f);
                add_bf16(p + "self_attn.q_proj.weight", {DFL_QD, H}, b + 3u, 0.05f);
                add_bf16(p + "self_attn.k_proj.weight", {KD, H}, b + 4u, 0.05f);
                add_bf16(p + "self_attn.v_proj.weight", {KD, H}, b + 5u, 0.05f);
                add_bf16(p + "self_attn.o_proj.weight", {H, DFL_QD}, b + 6u, 0.05f);
                add_bf16(p + "mlp.gate_proj.weight", {FF, H}, b + 7u, 0.05f);
                add_bf16(p + "mlp.up_proj.weight", {FF, H}, b + 8u, 0.05f);
                add_bf16(p + "mlp.down_proj.weight", {H, FF}, b + 9u, 0.05f);
            }
        }
        write_st_items_tree(dst / "model.safetensors", st);
    };

    const std::string model_cfg =
        R"({"architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{"num_hidden_layers":4,"vocab_size":64,"max_position_embeddings":512,"hidden_size":256,"intermediate_size":256,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,"sliding_window":128,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],"layer_rope_theta":{"sliding_attention":500000.0,"full_attention":0},"qk_scale_factor":3.87,"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}})";
    const std::string dfl_cfg =
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-5,"vocab_size":64,"sliding_window":128,"rope_parameters":{"rope_theta":500000.0},"dflash_config":{"block_size":16,"mask_token_id":60,"target_layer_ids":[1,3],"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}})";
    build_model(bf_dir, model_cfg, false, false);
    build_model(f32_dir, model_cfg, false, true);
    build_model(dfl_dir, dfl_cfg, true, false);

    const GgufFile bf_g = gguf_open(bf_dir.string());
    const GgufFile f32_g = gguf_open(f32_dir.string());
    const size_t expect_bf16_b = size_t(V * H * 2u);
    const std::vector<uint32_t> prompt = {1u, 4u, 9u, 15u, 23u, 31u, 42u, 7u, 18u, 29u, 51u, 60u};
    const uint32_t n_gen = 20u;

    auto read_logits_h = [&](tqllm::Engine & e) {
        std::vector<float> out(size_t(V), 0.0f);
        if (cudaMemcpy(out.data(), e.logits(), out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            ++fails;
        }
        return out;
    };
    auto max_diff = [&](const std::vector<float> & a, const std::vector<float> & b) {
        float d = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                ++fails;
                return 1e9f;
            }
            d = std::max(d, std::fabs(a[i] - b[i]));
        }
        return d;
    };
    auto step_logits = [&](tqllm::Engine & e) {
        for (size_t i = 0; i < prompt.size(); ++i) {
            (void)e.step(prompt[i], uint32_t(i), i + 1u == prompt.size(), nullptr);
        }
        return read_logits_h(e);
    };
    auto run_gen = [&](tqllm::muse_detail::MuseEngine & e, bool tree, std::vector<float> * first_lg = nullptr) {
        e.set_ignore_eos(true);
        e.set_tree(tree);
        e.spec_begin(prompt, n_gen, 0);
        if (first_lg) *first_lg = read_logits_h(e);
        while (e.spec_advance()) {}
        return e.spec_finish(nullptr);
    };

    // 1) 1-GPU BF16 native embedding: GPU vs host RAM + auto (-1) (plain + DFlash2 chain + DFlash2 tree).
    {
        auto g_gpu = make_muse_engine_gguf(bf_g, "", 512u, "", "bf16", false, {}, {}, false, 1, /*embed_host=*/0);
        auto g_ram = make_muse_engine_gguf(bf_g, "", 512u, "", "bf16", false, {}, {}, false, 1, /*embed_host=*/1);
        auto g_auto = make_muse_engine_gguf(bf_g, "", 512u, "", "bf16", false, {}, {}, false, 1, /*embed_host=*/-1);
        if (g_gpu->memory_report().placed_embed != 0u || g_gpu->memory_report().placeable_embed != expect_bf16_b ||
            g_ram->memory_report().placed_embed != expect_bf16_b || g_ram->memory_report().placeable_embed != 0u ||
            g_ram->kernels().find("(host)") == std::string::npos ||
            g_gpu->kernels().find("(host)") != std::string::npos ||
            (g_auto->memory_report().placed_embed + g_auto->memory_report().placeable_embed) != expect_bf16_b) {
            std::printf("FAIL [muse15_embed_host_1gpu_meta] gpu=%zu/%zu ram=%zu/%zu auto=%zu/%zu k=%s\n",
                        g_gpu->memory_report().placed_embed, g_gpu->memory_report().placeable_embed,
                        g_ram->memory_report().placed_embed, g_ram->memory_report().placeable_embed,
                        g_auto->memory_report().placed_embed, g_auto->memory_report().placeable_embed,
                        g_ram->kernels().c_str());
            ++fails;
        }
        std::vector<float> lg_gpu, lg_ram, lg_auto;
        const auto out_gpu = run_gen(*g_gpu, false, &lg_gpu);
        const auto out_ram = run_gen(*g_ram, false, &lg_ram);
        const auto out_auto = run_gen(*g_auto, false, &lg_auto);
        const float d_plain = max_diff(lg_gpu, lg_ram);
        const float d_auto = max_diff(lg_gpu, lg_auto);
        if (out_gpu != out_ram || out_gpu != out_auto || d_plain != 0.0f || d_auto != 0.0f) {
            std::printf("FAIL [muse15_embed_host_1gpu_plain] eq=%d/%d max_diff=%.9f/%.9f\n",
                        int(out_gpu == out_ram), int(out_gpu == out_auto), d_plain, d_auto);
            ++fails;
        }

        auto s_gpu = make_muse_engine_gguf(bf_g, "", 512u, dfl_dir.string(), "bf16", false, {}, {}, false, 1, /*embed_host=*/0);
        auto s_ram = make_muse_engine_gguf(bf_g, "", 512u, dfl_dir.string(), "bf16", false, {}, {}, false, 1, /*embed_host=*/1);
        const auto out_chain_gpu = run_gen(*s_gpu, false);
        const auto out_chain_ram = run_gen(*s_ram, false);
        const auto out_tree_gpu = run_gen(*s_gpu, true);
        const auto out_tree_ram = run_gen(*s_ram, true);
        if (out_chain_ram != out_gpu || out_chain_gpu != out_gpu ||
            out_tree_ram != out_gpu || out_tree_gpu != out_gpu) {
            std::printf("FAIL [muse15_embed_host_1gpu_dfl] chain_eq=%d tree_eq=%d\n",
                        int(out_chain_ram == out_gpu), int(out_tree_ram == out_gpu));
            ++fails;
        }
    }

    // 2) Q8_0 native embedding (TQ GGUF format): 1-GPU + DFlash2 + 2-GPU TP=2 bit-exact parity.
    {
        GgufFile q8_g = bf_g;
        const size_t n_blocks = size_t(V) * size_t(H / 32u);
        const size_t expect_q8_b = n_blocks * 34u;
        const auto q8_vals = det_vals_tree(size_t(V * H), 1709u, 0.35f);
        std::vector<char> q8_raw(expect_q8_b);
        for (size_t b = 0; b < n_blocks; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(q8_vals[b * 32u + size_t(i)]));
            const float d = amax / 127.0f;
            const uint16_t dh = f32_to_f16_u16(d);
            char * dst = q8_raw.data() + b * 34u;
            std::memcpy(dst, &dh, 2u);
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                const int q = std::max(-127, std::min(127, int(std::lrint(q8_vals[b * 32u + size_t(i)] * id))));
                dst[2 + i] = static_cast<char>(static_cast<int8_t>(q));
            }
        }
        auto & te = q8_g.tensors.at("token_embd.weight");
        te.type = GGML_Q8_0;
        te.bytes = expect_q8_b;
        te.make = [q8_raw]() { return q8_raw; };

        auto q_gpu = make_muse_engine_gguf(q8_g, "", 512u, dfl_dir.string(), "bf16", false, {}, {}, false, 1, /*embed_host=*/0);
        auto q_ram = make_muse_engine_gguf(q8_g, "", 512u, dfl_dir.string(), "bf16", false, {}, {}, false, 1, /*embed_host=*/1);
        std::vector<float> lg_q_gpu, lg_q_ram;
        const auto out_q_gpu = run_gen(*q_gpu, true, &lg_q_gpu);
        const auto out_q_ram = run_gen(*q_ram, true, &lg_q_ram);
        const float d_q8 = max_diff(lg_q_gpu, lg_q_ram);
        if (q_ram->memory_report().placed_embed != expect_q8_b || q_gpu->memory_report().placeable_embed != expect_q8_b ||
            out_q_gpu != out_q_ram || d_q8 != 0.0f) {
            std::printf("FAIL [muse15_embed_host_q8] bytes=%zu/%zu eq=%d max_diff=%.9f\n",
                        q_ram->memory_report().placed_embed, q_gpu->memory_report().placeable_embed,
                        int(out_q_gpu == out_q_ram), d_q8);
            ++fails;
        }
        const std::vector<int> devs2 = (dev_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0, 0};
        auto qtp_gpu = make_muse_engine_gguf(q8_g, "", 512u, dfl_dir.string(), "bf16", false, {}, devs2, true, 1, /*embed_host=*/0);
        auto qtp_ram = make_muse_engine_gguf(q8_g, "", 512u, dfl_dir.string(), "bf16", false, {}, devs2, true, 1, /*embed_host=*/1);
        const auto out_qtp_gpu = run_gen(*qtp_gpu, false);
        const auto out_qtp_ram = run_gen(*qtp_ram, false);
        if (qtp_ram->memory_report().placed_embed != expect_q8_b || out_qtp_gpu != out_qtp_ram) {
            std::printf("FAIL [muse15_embed_host_q8_tp2] bytes=%zu eq=%d\n",
                        qtp_ram->memory_report().placed_embed, int(out_qtp_gpu == out_qtp_ram));
            ++fails;
        }
    }

    // 3) Non-native F32 embedding converted row-by-row directly into BF16 mapped host RAM.
    {
        auto f_gpu = make_muse_engine_gguf(f32_g, "", 512u, "", "bf16", false, {}, {}, false, 1, /*embed_host=*/0);
        auto f_ram = make_muse_engine_gguf(f32_g, "", 512u, "", "bf16", false, {}, {}, false, 1, /*embed_host=*/1);
        std::vector<float> lg_gpu, lg_ram;
        const auto out_gpu = run_gen(*f_gpu, false, &lg_gpu);
        const auto out_ram = run_gen(*f_ram, false, &lg_ram);
        const float d_f32 = max_diff(lg_gpu, lg_ram);
        if (f_ram->memory_report().placed_embed != expect_bf16_b || out_gpu != out_ram || d_f32 != 0.0f) {
            std::printf("FAIL [muse15_embed_host_f32] bytes=%zu eq=%d max_diff=%.9f\n",
                        f_ram->memory_report().placed_embed, int(out_gpu == out_ram), d_f32);
            ++fails;
        }
    }

    // 4) 2-GPU --split layer + DFlash2 drafter and 2-GPU --split tp + DFlash2 TP=2 drafter (linear AND block-16 tree).
    {
        const std::vector<int> devs2 = (dev_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0, 0};
        auto ls_gpu = make_muse_engine_gguf(bf_g, "", 512u, dfl_dir.string(), "bf16", true, {2u}, devs2, false, 1, /*embed_host=*/0);
        auto ls_ram = make_muse_engine_gguf(bf_g, "", 512u, dfl_dir.string(), "bf16", true, {2u}, devs2, false, 1, /*embed_host=*/1);
        const auto out_ls_gpu = run_gen(*ls_gpu, false);
        const auto out_ls_ram = run_gen(*ls_ram, false);
        const auto out_ls_tree = run_gen(*ls_gpu, true);
        if (ls_ram->memory_report().placed_embed != expect_bf16_b || out_ls_ram != out_ls_gpu || out_ls_tree != out_ls_gpu) {
            std::printf("FAIL [muse15_embed_host_split_layer] bytes=%zu eq=%d tree_eq=%d\n",
                        ls_ram->memory_report().placed_embed, int(out_ls_ram == out_ls_gpu), int(out_ls_tree == out_ls_gpu));
            ++fails;
        }

        auto tp_gpu = make_muse_engine_gguf(bf_g, "", 512u, dfl_dir.string(), "bf16", false, {}, devs2, true, 1, /*embed_host=*/0);
        auto tp_ram = make_muse_engine_gguf(bf_g, "", 512u, dfl_dir.string(), "bf16", false, {}, devs2, true, 1, /*embed_host=*/1);
        // Use step() for full TP=2 logits (spec_begin enables fast_greedy_head_, skipping logits_ writes).
        const auto lg_tp_gpu = step_logits(*tp_gpu);
        const auto lg_tp_ram = step_logits(*tp_ram);
        const float d_tp = max_diff(lg_tp_gpu, lg_tp_ram);
        const auto out_tp_gpu = run_gen(*tp_gpu, false);
        const auto out_tp_ram = run_gen(*tp_ram, false);
        // Exercise block-16 tree verification + cached KV descriptor compaction on 2-GPU TP=2 across multiple turns.
        const auto out_tp_tree1 = run_gen(*tp_gpu, true);
        const auto out_tp_tree2 = run_gen(*tp_gpu, true);
        if (tp_ram->memory_report().placed_embed != expect_bf16_b ||
            tp_gpu->memory_report().placeable_embed != expect_bf16_b ||
            tp_ram->kernels().find("(host)/tp:2") == std::string::npos ||
            out_tp_ram != out_tp_gpu || out_tp_tree1 != out_tp_gpu || out_tp_tree2 != out_tp_gpu || d_tp != 0.0f) {
            std::printf("FAIL [muse15_embed_host_tp2] bytes=%zu/%zu k=%s eq=%d tree=%d/%d max_diff=%.9f\n",
                        tp_ram->memory_report().placed_embed, tp_gpu->memory_report().placeable_embed,
                        tp_ram->kernels().c_str(), int(out_tp_ram == out_tp_gpu),
                        int(out_tp_tree1 == out_tp_gpu), int(out_tp_tree2 == out_tp_gpu), d_tp);
            ++fails;
        }
    }

    // 5) --np 4 multi-slot batched verify + DFlash2 draft_multi with host RAM embeddings.
    {
        const std::vector<std::vector<uint32_t>> p4 = {
            {1u, 4u, 9u, 15u, 23u, 31u},
            {2u, 7u, 13u, 19u, 28u, 37u, 44u},
            {3u, 8u, 14u, 21u, 33u, 45u, 56u, 58u},
            {5u, 11u, 17u, 25u, 34u, 48u, 59u},
        };
        auto run_np4 = [&](int emb_mode) {
            auto e = make_muse_engine_gguf(bf_g, "", 512u, dfl_dir.string(), "bf16", false, {}, {}, false, 4, emb_mode);
            if (emb_mode == 1 && e->memory_report().placed_embed != expect_bf16_b) {
                std::printf("FAIL [muse15_embed_host_np4_meta] bytes=%zu\n", e->memory_report().placed_embed);
                ++fails;
            }
            for (int s = 0; s < 4; ++s) {
                e->select_slot(s);
                e->set_ignore_eos(true);
                e->spec_begin(p4[size_t(s)], 12u, 0);
            }
            bool done[4] = {false, false, false, false};
            for (int it = 0; it < 64; ++it) {
                int ids[4]{}, nl = 0;
                for (int s = 0; s < 4; ++s) if (!done[s]) ids[nl++] = s;
                if (nl == 0) break;
                bool sd[4]{};
                e->spec_step(ids, nl, sd);
                for (int i = 0; i < nl; ++i) done[ids[i]] = sd[i];
            }
            std::vector<std::vector<uint32_t>> outs(4);
            for (int s = 0; s < 4; ++s) {
                e->select_slot(s);
                outs[size_t(s)] = e->spec_finish(nullptr);
            }
            return outs;
        };
        const auto np4_gpu = run_np4(0);
        const auto np4_ram = run_np4(1);
        if (np4_ram != np4_gpu || np4_ram[0].size() != 12u) {
            std::puts("FAIL [muse15_embed_host_np4] multi-slot host embed != gpu embed");
            ++fails;
        }
    }

    std::printf("case %-18s devs=%d -> %s\n", "muse15_embed_host", dev_count, fails ? "FAIL" : "PASS");
    return fails;
}

int run_muse15_exact_path_case(const std::filesystem::path & dir) {
    int fails = 0;
    const std::string tqt4 = (dir / "muse15_tqt4_quant.gguf").string();
    const std::string tqt3 = (dir / "muse15_tqt3_all_quant.gguf").string();
    if (!std::filesystem::exists(tqt4) || !std::filesystem::exists(tqt3)) {
        std::puts("FAIL [muse15_exact_path] missing synthetic tqt4/tqt3 GGUFs");
        return 1;
    }

    // 1. Model-level --exact strict succeeds with empty fit_note() once exact_path is true.
    {
        EngineOptions opts;
        opts.exact = true;
        opts.exact_strict = true;
        try {
            Model m(tqt4, "", 256u, 1, opts);
            if (!m.fit_note().empty()) {
                std::printf("FAIL [muse15_exact_path] unexpected fit_note under --exact strict: %s\n", m.fit_note().c_str());
                ++fails;
            }
        } catch (const std::exception & e) {
            std::printf("FAIL [muse15_exact_path] --exact strict threw: %s\n", e.what());
            ++fails;
        }
    }

    auto copy_logits = [](const muse_detail::MuseEngine & e, size_t v) {
        std::vector<float> out(v);
        muse_detail::ck(cudaMemcpy(out.data(), e.logits(), v * sizeof(float), cudaMemcpyDeviceToHost));
        return out;
    };
    auto diff_stats = [](const std::vector<float> & a, const std::vector<float> & b) {
        double sum = 0.0, mx = 0.0;
        bool bad = false;
        size_t ia = 0, ib = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) bad = true;
            const double d = std::fabs(double(a[i]) - double(b[i]));
            sum += d;
            mx = std::max(mx, d);
            if (a[i] > a[ia]) ia = i;
            if (b[i] > b[ib]) ib = i;
        }
        return std::make_tuple(mx, sum / double(a.size()), ia == ib, bad);
    };

    const int n_pf = 128;
    std::vector<uint32_t> prompt(n_pf, 0u);
    for (int i = 0; i < n_pf; ++i) prompt[size_t(i)] = uint32_t((i * 7 + 3) % 64);

    for (const auto & [name, path] : {std::pair<const char *, std::string>{"tqt4", tqt4},
                                      std::pair<const char *, std::string>{"tqt3", tqt3}}) {
        const GgufFile f = gguf_open(path);
        auto e_on = make_muse_engine_gguf(f, "", 256u, "", "bf16", false, {}, {}, false, 1, 0, 0, 0, true, false);
        auto e_off = make_muse_engine_gguf(f, "", 256u, "", "bf16", false, {}, {}, false, 1, 0, 0, 0, false, false);
        auto e_ref = make_muse_engine_gguf(f, "", 256u, "", "bf16", false, {}, {}, false, 1, 0, 0, 0, true, false);

        if (e_on->exact_policy_.allow_i8_prefill || e_on->exact_policy_.allow_fp8_prefill ||
            e_on->exact_policy_.allow_nvf4_dyn_a4 || e_on->exact_policy_.allow_f16acc_gemm ||
            e_on->devs_[0].i8 || e_on->devs_[0].fp8) {
            std::printf("FAIL [muse15_exact_path:%s] exact=true left an approx prefill path active\n", name);
            ++fails;
        }
        if (!e_off->exact_policy_.allow_i8_prefill || !e_off->exact_policy_.allow_fp8_prefill ||
            !e_off->exact_policy_.allow_nvf4_dyn_a4 || !e_off->exact_policy_.allow_f16acc_gemm) {
            std::printf("FAIL [muse15_exact_path:%s] exact=false did not enable fast prefill switches\n", name);
            ++fails;
        }
        if (has_mma_m16n8() && (!e_on->devs_[0].gemm_w.p || e_off->devs_[0].gemm_w.p)) {
            std::printf("FAIL [muse15_exact_path:%s] ctx=256 allocation split mismatch (on=%d off=%d)\n",
                        name, int(e_on->devs_[0].gemm_w.p != nullptr), int(e_off->devs_[0].gemm_w.p != nullptr));
            ++fails;
        }

        // Token-by-token step() reference uses FP32-accumulated matvec at every position.
        for (int i = 0; i < n_pf; ++i) {
            (void) e_ref->step(prompt[size_t(i)], uint32_t(i), i + 1 == n_pf, nullptr);
        }
        e_on->forward(prompt.data(), n_pf, 0u, true, false);
        e_off->forward(prompt.data(), n_pf, 0u, true, false);
        e_on->synchronize();
        e_off->synchronize();

        const size_t V = e_ref->vocab();
        const auto l_ref = copy_logits(*e_ref, V);
        const auto l_on = copy_logits(*e_on, V);
        const auto l_off = copy_logits(*e_off, V);
        const auto [mx_on, mean_on, top1_on, bad_on] = diff_stats(l_on, l_ref);
        const auto [mx_off, mean_off, top1_off, bad_off] = diff_stats(l_off, l_ref);
        std::printf("  exact_path %-4s n=%d vs step(): exact_on max=%.5f mean=%.5f top1=%d | exact_off max=%.5f mean=%.5f top1=%d\n",
                    name, n_pf, mx_on, mean_on, int(top1_on), mx_off, mean_off, int(top1_off));
        if (bad_on || bad_off || !top1_on || mx_on > 0.06) {
            std::printf("FAIL [muse15_exact_path:%s] exact_on non-finite, top1 mismatch, or >0.06 from step()\n", name);
            ++fails;
        }
    }

    // 2. ctx=512 (rows_=256 > 128) exercises the Int8Gemm allocation split on default_on cards.
    {
        const GgufFile f = gguf_open(tqt4);
        auto e_on = make_muse_engine_gguf(f, "", 512u, "", "bf16", false, {}, {}, false, 1, 0, 0, 0, true, false);
        auto e_off = make_muse_engine_gguf(f, "", 512u, "", "bf16", false, {}, {}, false, 1, 0, 0, 0, false, false);
        if (e_on->rows_ < 256 || e_off->rows_ < 256) {
            std::printf("FAIL [muse15_exact_path:ctx512] expected rows_>=256, got on=%d off=%d\n", e_on->rows_, e_off->rows_);
            ++fails;
        }
        if (e_on->devs_[0].i8) {
            std::puts("FAIL [muse15_exact_path:ctx512] exact=true allocated Int8Gemm");
            ++fails;
        }
        if (tqllm_cuda::Int8Gemm::default_on() && tqllm_cuda::Int8Gemm::supported() && !e_off->devs_[0].i8) {
            std::puts("FAIL [muse15_exact_path:ctx512] exact=false did not allocate Int8Gemm on default_on GPU");
            ++fails;
        }
        std::vector<uint32_t> p256(256u, 0u);
        for (size_t i = 0; i < p256.size(); ++i) p256[i] = uint32_t((i * 7 + 3) % 64);
        e_on->forward(p256.data(), 256, 0u, true, false);
        e_off->forward(p256.data(), 256, 0u, true, false);
        e_on->synchronize();
        e_off->synchronize();
        const auto [mx, mean, top1, bad] = diff_stats(copy_logits(*e_on, e_on->vocab()), copy_logits(*e_off, e_off->vocab()));
        std::printf("  exact_path tqt4 ctx=512 n=256: rows=%d i8_off=%d max=%.5f mean=%.5f top1=%d\n",
                    e_off->rows_, int(e_off->devs_[0].i8 != nullptr), mx, mean, int(top1));
        if (bad) {
            std::puts("FAIL [muse15_exact_path:ctx512] non-finite logits");
            ++fails;
        }
        if (tqllm_cuda::Int8Gemm::supported()) {
            auto e_on_i8 = make_muse_engine_gguf(f, "", 512u, "", "bf16", false, {}, {}, false, 1, 0, 0, 0, true, false, 1, -1);
            auto e_off_no8 = make_muse_engine_gguf(f, "", 512u, "", "bf16", false, {}, {}, false, 1, 0, 0, 0, false, false, 0, 0);
            if (!e_on_i8->exact_policy_.allow_i8_prefill || !e_on_i8->devs_[0].i8) {
                std::puts("FAIL [muse15_exact_path:prefill_int8_on] exact=true + prefill_int8=1 did not enable Int8Gemm");
                ++fails;
            }
            if (e_off_no8->exact_policy_.allow_i8_prefill || e_off_no8->exact_policy_.allow_fp8_prefill || e_off_no8->devs_[0].i8) {
                std::puts("FAIL [muse15_exact_path:prefill_off] exact=false + prefill_int8=0/fp8=0 left INT8/FP8 enabled");
                ++fails;
            }
            e_on_i8->forward(p256.data(), 256, 0u, true, false);
            e_off_no8->forward(p256.data(), 256, 0u, true, false);
            e_on_i8->synchronize();
            e_off_no8->synchronize();
            const auto [mx2, mean2, top1_2, bad2] = diff_stats(copy_logits(*e_on_i8, e_on_i8->vocab()),
                                                               copy_logits(*e_off_no8, e_off_no8->vocab()));
            std::printf("  exact_path tqt4 override: on+i8 vs off+no8 max=%.5f mean=%.5f top1=%d\n",
                        mx2, mean2, int(top1_2));
            if (bad2) {
                std::puts("FAIL [muse15_exact_path:override] non-finite logits");
                ++fails;
            }
        }
    }

    // 3. GGML_FQ4 1-GPU (ctx=1024, rows_>256) and TP=2 (ctx=256) allocation sync with dispatch.
    const auto fq4_dir = dir / "muse15_fq4_hf";
    if (std::filesystem::exists(fq4_dir / "model.safetensors") && has_mma_m16n8()) {
        const GgufFile fq4_g = gguf_open(fq4_dir.string());
        auto fq4_on = make_muse_engine_gguf(fq4_g, "", 1024u, "", "bf16", false, {}, {}, false, 1, 0, 0, 0, true, false);
        auto fq4_off = make_muse_engine_gguf(fq4_g, "", 1024u, "", "bf16", false, {}, {}, false, 1, 0, 0, 0, false, false);
        if (fq4_on->devs_[0].gemm_w.p || fq4_on->devs_[0].i8) {
            std::puts("FAIL [muse15_exact_path:fq4_1gpu] exact=true allocated unused gemm_w/i8 for FQ4");
            ++fails;
        }
        if (fq4_off->rows_ <= 256 || !fq4_off->devs_[0].gemm_w.p) {
            std::printf("FAIL [muse15_exact_path:fq4_1gpu] exact=false rows=%d missing gemm_w for FQ4\n", fq4_off->rows_);
            ++fails;
        }
        auto fq4_tp_on = make_muse_engine_gguf(fq4_g, "", 256u, "", "bf16", false, {}, std::vector<int>{0, 0}, true, 1, 0, 0, 0, true, false);
        if (fq4_tp_on->devs_[0].gemm_w.p || fq4_tp_on->devs_[1].gemm_w.p) {
            std::puts("FAIL [muse15_exact_path:fq4_tp2] exact=true allocated gemm_w for FQ4 TP=2 at ctx=256");
            ++fails;
        }
    }

    std::printf("case %-18s -> %s\n", "muse15_exact_path", fails ? "FAIL" : "PASS");
    return fails;
}

int check_multicta_norm_prep();

int run_muse15_extra_cases(const std::filesystem::path & dir, int dev_count) {
    int fails = 0;
    fails += check_multicta_norm_prep();
    fails += run_muse15_bf16_np4_batch_cap_case(dir);
    fails += run_muse15_tree_verify_case(dir);
    fails += run_muse15_volta_splitk_tile_case();
    fails += run_muse15_embed_host_case(dir, dev_count);
    fails += run_muse15_exact_path_case(dir);
    return fails;
}

}  // namespace tqllm
