#include "device_caps.hpp"
#include "fitq_codec.hpp"
#include "fitq_file.hpp"
#include "fitq_fixture.hpp"
#include "fitq_mat.hpp"
#include "fitq_reference.hpp"
#include "gguf.hpp"
#include "packed_experts.hpp"
#include "qwen4exp_kernels.cuh"
#include "weight_format.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace fitq_reference;
using namespace tqllm;

constexpr int hidden = 256, ff = 128, experts = 5;

void check_cuda(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(std::string("FITQ test CUDA error: ") + cudaGetErrorString(err));
}

void run_swiglu_bf16_h(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * o, size_t n) {
    tqllm_cuda::fn_swiglu_bf16_h(g, u, o, int64_t(n), nullptr);
    check_cuda(cudaGetLastError());
}

template<class T>
struct Device {
    T * p = nullptr;
    explicit Device(size_t n) { check_cuda(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device &) = delete;
    Device & operator=(const Device &) = delete;
    void put(std::span<const T> x) { check_cuda(cudaMemcpy(p, x.data(), x.size_bytes(), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) {
        std::vector<T> x(n);
        check_cuda(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return x;
    }
};

std::vector<float> inputs(size_t n) {
    std::vector<float> out(n);
    uint32_t state = 0x12345678;
    for (auto & x : out) {
        state = 1664525u * state + 1013904223u;
        x = float(int(state >> 16) - 32768) / 32641.f;
    }
    return out;
}

uint8_t fitq_code_of(const fitq::Record & r) {
    if (r.kind == "plain8") return kFitqCodePlain8;
    constexpr std::string_view kCodes[] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};
    for (uint8_t i = 0; i < 7; ++i)
        if (r.code == kCodes[i]) return i;
    throw std::runtime_error("unexpected FITQ code: " + r.code);
}

std::vector<char> expert_payload(int code, int max_code, int rows, int cols, int seed) {
    FitqMat hdr;
    hdr.code = uint8_t(code);
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(cols);
    hdr.rot_in_log2 = uint8_t(std::min<unsigned>(std::countr_zero(unsigned(cols)), 9u));
    hdr.rot_out_log2 = (rows % 128 == 0) ? 7 : 0;
    hdr.flags = uint8_t((hdr.rot_in_log2 ? 2 : 0) | (hdr.rot_out_log2 ? 1 : 0));
    hdr.sign_bytes = hdr.rot_in_log2 ? uint32_t(((cols + 31) / 32) * 4) : 0;
    hdr.row_scale_bytes = uint32_t(2 * rows);
    hdr.out_sign_bytes = hdr.rot_out_log2 ? uint32_t(((rows + 31) / 32) * 4) : 0;
    hdr.unit = 0.125f + seed / 128.f;
    hdr.centre = fitq_code_centre(uint8_t(code));
    if (code == 7) hdr.unit = 1.f;
    uint64_t block, bytes, max_bytes;
    check(gguf_block_layout(GGML_FITQ_T2 + code, block, bytes) &&
          gguf_block_layout(GGML_FITQ_T2 + max_code, block, max_bytes), "test expert block layout");
    const size_t tiles = size_t(rows) * cols / block;
    hdr.stream_bytes = uint32_t(tiles * bytes);
    const size_t prefix = sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes + hdr.out_sign_bytes;
    const size_t aligned_prefix = (prefix + 15) & ~size_t(15);
    hdr.slot_bytes = uint32_t((aligned_prefix + tiles * max_bytes + 63) & ~size_t(63));
    std::vector<char> out(hdr.slot_bytes);
    std::memcpy(out.data(), &hdr, sizeof hdr);
    uint32_t state = seed + 1u;
    auto fill = [&](size_t offset, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            state = 1664525u * state + 1013904223u;
            out[offset + i] = char(state >> 24);
        }
    };
    fill(sizeof hdr, hdr.sign_bytes);
    const uint16_t scale = uint16_t(0x3000 + 16 * seed);
    for (int r = 0; r < rows; ++r)
        std::memcpy(out.data() + sizeof hdr + hdr.sign_bytes + 2 * r, &scale, sizeof scale);
    fill(prefix - hdr.out_sign_bytes, hdr.out_sign_bytes + hdr.stream_bytes);
    return out;
}

void check_external_pack(const MixedExpertCache::Source & source) {
    const fitq_test::TempFolder temp;
    const auto path = (temp.path / "experts.pack").string();
    using Field = uint32_t FitqSlot::*;
    const auto write = [&](Field field, bool bad_code = false) {
        write_packed_experts(path, 1, experts, false, [&](int l, int e) {
            auto parts = repack_expert(source(l, e), hidden, ff, false);
            if (e == experts - 1 && (field || bad_code)) {
                FitqSlot hdr;
                std::memcpy(&hdr, parts[4].data(), sizeof hdr);
                if (field) hdr.*field = UINT32_MAX;
                if (bad_code) hdr.code = 8;
                std::memcpy(parts[4].data(), &hdr, sizeof hdr);
            }
            return parts;
        });
    };
    const auto validate = [&] {
        const auto pack = open_packed(path);
        const GgufBytes bytes{pack.map, pack.bytes};
        try {
            validate_slot_pack(pack, bytes, 0, hidden, ff, source);
        } catch (...) {
            munmap(const_cast<char *>(pack.map), pack.bytes);
            throw;
        }
        munmap(const_cast<char *>(pack.map), pack.bytes);
    };
    write(nullptr);
    validate();
    for (const auto & [field, name] : {std::pair<Field, const char *>{&FitqSlot::rows, "rows"},
                                       {&FitqSlot::sign_bytes, "sign_bytes"}, {&FitqSlot::slot_bytes, "slot_bytes"},
                                       {nullptr, "code"}}) {
        write(field, !field);
        std::string error;
        try { validate(); } catch (const std::runtime_error & e) { error = e.what(); }
        check(error.find("expert 4 down") != std::string::npos && error.find(name) != std::string::npos,
              "external pack did not refuse " + std::string(name) + ": " + error);
    }
    std::puts("fitq-expert-bank: valid external pack accepted; bad rows, stream offset, slot_bytes and code refused");
}

void check_bank() {
    std::array<std::array<std::vector<char>, 3>, experts> data;
    for (int e = 0; e < experts; ++e) {
        data[e][0] = expert_payload(2 + e, 6, ff, hidden, e);
        data[e][1] = expert_payload(e == experts - 1 ? 7 : 2 + e, 7, ff, hidden, e + experts);
        data[e][2] = expert_payload(6 - e, 6, hidden, ff, e + 2 * experts);
    }
    auto source = [&](int, int id) {
        std::array<ExpertPayload, 3> out{};
        for (int p = 0; p < 3; ++p) out[p] = {GGML_FITQ_EXPS, {data[id][p].data(), data[id][p].size()}};
        return out;
    };
    check_external_pack(source);
    MixedExpertCache cache(1, experts, hidden, ff, experts, 16u << 20, source, nullptr);
    constexpr int n = 35, A = n * experts;
    std::vector<int> ids(A);
    for (int a = 0; a < A; ++a) ids[a] = (a + a / experts) % experts;
    const auto slots = cache.prepare(0, ids);
    const auto layout = cache.bank_layout(0);
    const size_t bytes = data[0][0].size() + data[0][1].size() + data[0][2].size();
    check(layout.block == bytes && cache.stats().device_bytes == experts * bytes, "padded FITQ bank size");
    const auto * wf = expert_weight_format(GGML_FITQ_EXPS);
    check(wf && wf->has_expert_matvec() && wf->has_expert_a8() && wf->u4h_id() == -1, "FITQ bank format");
    const auto x = inputs(n * hidden);
    const auto down_x = inputs(A * ff);
    std::vector<__half> half(A * ff);
    std::transform(down_x.begin(), down_x.end(), half.begin(), [](float v) { return __float2half_rn(v); });
    Device<float> dx(x.size()), eg(A * ff), eu(A * ff), ed(A * hidden);
    Device<__half> ax(half.size());
    dx.put(x); ax.put(half);
    Device<int> dev_slots(A), counts(experts), groups(A);
    dev_slots.put(slots);
    std::vector<int> count(experts), grouped(A);
    for (int a = 0; a < A; ++a) grouped[slots[a] * n + count[slots[a]]++] = a;
    counts.put(count); groups.put(grouped);
    const A8ExpertRoutes flat{dev_slots.p, nullptr, nullptr, n, experts};
    const A8ExpertRoutes wide{nullptr, counts.p, groups.p, n, experts, experts, n};
    auto products = [&](MixedExpertCache & bank, const A8ExpertRoutes & routes) {
        wf->expert_gateup_a8(bank.gate(), bank.up(), ff, dx.p, routes, {eg.p}, {eu.p}, false, nullptr);
        wf->expert_down_a8(bank.down(), hidden, ax.p, routes, {ed.p}, false, nullptr);
    };
    products(cache, flat);
    const std::array expected{eg.get(A * ff), eu.get(A * ff), ed.get(A * hidden)};
    const auto same = [](std::span<const float> a, std::span<const float> b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
    };
    auto poison = [&] {
        // All-one float bits are NaN; never compare a previous launch's results.
        check_cuda(cudaMemset(eg.p, 0xff, A * ff * sizeof(float)));
        check_cuda(cudaMemset(eu.p, 0xff, A * ff * sizeof(float)));
        check_cuda(cudaMemset(ed.p, 0xff, A * hidden * sizeof(float)));
        check_cuda(cudaDeviceSynchronize());
    };
    poison();
    products(cache, wide);
    check(same(eg.get(A * ff), expected[0]) && same(eu.get(A * ff), expected[1]) &&
          same(ed.get(A * hidden), expected[2]), "FITQ 32-column tiles differ from decode");
    {
        constexpr int DC = tqllm_cuda::kDedupCols, DS = tqllm_cuda::kDedupStride;
        std::vector<int> dedup_host(size_t(A) * DS, -1);
        std::vector<int> open_at(experts, -1);
        int ng = 0;
        for (int a = 0; a < A; ++a) {
            const int sl = slots[a];
            int & at = open_at[sl];
            if (at < 0 || dedup_host[size_t(at) * DS + 1] == DC) {
                at = ng++;
                dedup_host[size_t(at) * DS] = sl;
                dedup_host[size_t(at) * DS + 1] = 0;
            }
            int * e = dedup_host.data() + size_t(at) * DS;
            const int col = e[1]++;
            e[2 + col] = a / experts;
            e[2 + DC + col] = a;
        }
        Device<int> dev_dedup(dedup_host.size());
        dev_dedup.put(dedup_host);
        const A8ExpertRoutes dedup_routes{dev_slots.p, nullptr, nullptr, n, experts, 0, 0, dev_dedup.p, A};
        poison();
        products(cache, dedup_routes);
        check(same(eg.get(A * ff), expected[0]) && same(eu.get(A * ff), expected[1]) &&
              same(ed.get(A * hidden), expected[2]), "FITQ dedup decode differs from flat decode");

        // Verify fused gate/up epilogue + SwiGLU + down A8 matches the 3-kernel path bit-for-bit.
        Device<__nv_bfloat16> ref_g(A * ff), ref_u(A * ff), ref_ed(A * hidden), fused_ed(A * hidden);
        Device<__half> ref_ax(A * ff);
        wf->expert_gateup_a8(cache.gate(), cache.up(), ff, dx.p, flat, {ref_g.p}, {ref_u.p}, true, nullptr);
        run_swiglu_bf16_h(ref_g.p, ref_u.p, ref_ax.p, size_t(A) * ff);
        wf->expert_down_a8(cache.down(), hidden, ref_ax.p, flat, {ref_ed.p}, true, nullptr);
        const auto expected_bf16 = ref_ed.get(A * hidden);
        for (const auto & r : {flat, dedup_routes}) {
            check_cuda(cudaMemset(fused_ed.p, 0xff, A * hidden * sizeof(__nv_bfloat16)));
            wf->expert_moe_a8_fused(cache.gate(), cache.up(), cache.down(), ff, hidden, dx.p, r, fused_ed.p,
                                    nullptr, nullptr, nullptr, {}, nullptr);
            const auto got = fused_ed.get(A * hidden);
            check(std::memcmp(got.data(), expected_bf16.data(), got.size() * sizeof(__nv_bfloat16)) == 0,
                  "FITQ fused MoE decode differs from 3-step reference");
        }
        // Zero-alloc CUDA graph capture & replay for fused MoE (flat + dedup).
        Device<char> gate_ws(wf->expert_a8_act_bytes(hidden, A, true));
        Device<char> down_ws(wf->expert_a8_act_bytes(ff, A, false));
        Device<char> extra_ws(wf->expert_moe_a8_fused_extra_bytes(ff, hidden, flat));
        for (const auto & r : {flat, dedup_routes}) {
            cudaGraph_t fgraph = nullptr;
            cudaGraphExec_t fexec = nullptr;
            check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
            wf->expert_moe_a8_fused(cache.gate(), cache.up(), cache.down(), ff, hidden, dx.p, r, fused_ed.p,
                                    cudaStreamPerThread, gate_ws.p, down_ws.p, {}, extra_ws.p);
            check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &fgraph));
            size_t fnodes_n = 0;
            check_cuda(cudaGraphGetNodes(fgraph, nullptr, &fnodes_n));
            std::vector<cudaGraphNode_t> fnodes(fnodes_n);
            check_cuda(cudaGraphGetNodes(fgraph, fnodes.data(), &fnodes_n));
            for (auto node : fnodes) {
                cudaGraphNodeType ntype{};
                check_cuda(cudaGraphNodeGetType(node, &ntype));
                check(ntype != cudaGraphNodeTypeMemAlloc && ntype != cudaGraphNodeTypeMemFree,
                      "FITQ fused MoE graph capture inserted allocation/free node");
            }
            check_cuda(cudaGraphInstantiate(&fexec, fgraph, 0));
            for (int i = 0; i < 2; ++i) {
                check_cuda(cudaMemset(fused_ed.p, 0xff, A * hidden * sizeof(__nv_bfloat16)));
                check_cuda(cudaGraphLaunch(fexec, cudaStreamPerThread));
                check_cuda(cudaStreamSynchronize(cudaStreamPerThread));
                const auto got = fused_ed.get(A * hidden);
                check(std::memcmp(got.data(), expected_bf16.data(), got.size() * sizeof(__nv_bfloat16)) == 0,
                      "FITQ fused MoE graph replay differs from reference");
            }
            check_cuda(cudaGraphExecDestroy(fexec));
            check_cuda(cudaGraphDestroy(fgraph));
        }
        // Verify gridDim.y > 65535 chunking (y0 offset) on both dot_dedup and fused down kernels.
        {
            const int big_groups = 65537;
            std::vector<int> big_dedup(size_t(big_groups) * DS, -1);
            big_dedup[0] = slots[0];
            big_dedup[1] = 1;
            big_dedup[2] = 0;
            big_dedup[2 + DC] = 0;
            int * tail = big_dedup.data() + size_t(big_groups - 1) * DS;
            tail[0] = slots[1];
            tail[1] = 1;
            tail[2] = 0;
            tail[2 + DC] = 1;
            Device<int> dev_big_dedup(big_dedup.size());
            dev_big_dedup.put(big_dedup);
            const std::vector<int> two_slots{slots[0], slots[1]};
            Device<int> dev_two_slots(two_slots.size());
            dev_two_slots.put(two_slots);
            const A8ExpertRoutes big_r{dev_two_slots.p, nullptr, nullptr, 1, 2, 0, 0, dev_big_dedup.p, big_groups};
            Device<__nv_bfloat16> big_ed(size_t(2) * hidden);
            check_cuda(cudaMemset(big_ed.p, 0xff, size_t(2) * hidden * sizeof(__nv_bfloat16)));
            wf->expert_moe_a8_fused(cache.gate(), cache.up(), cache.down(), ff, hidden, dx.p, big_r, big_ed.p,
                                    nullptr, nullptr, nullptr, {}, nullptr);
            const auto got_big = big_ed.get(size_t(2) * hidden);
            check(std::memcmp(got_big.data(), expected_bf16.data(), size_t(2) * hidden * sizeof(__nv_bfloat16)) == 0,
                  "FITQ fused MoE gridDim.y > 65535 chunking differs from reference");
        }
    }
    {
        Device<char> scratch(wf->expert_a8_act_bytes(hidden, A, true));
        Device<char> extra(wf->expert_moe_a8_fused_extra_bytes(ff, hidden, flat));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        wf->expert_gateup_a8(cache.gate(), cache.up(), ff, dx.p, flat, {eg.p}, {eu.p}, false, cudaStreamPerThread, scratch.p, {}, extra.p);
        wf->expert_down_a8(cache.down(), hidden, ax.p, flat, {ed.p}, false, cudaStreamPerThread, scratch.p, extra.p);
        check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph));
        size_t node_count = 0;
        check_cuda(cudaGraphGetNodes(graph, nullptr, &node_count));
        std::vector<cudaGraphNode_t> nodes(node_count);
        check_cuda(cudaGraphGetNodes(graph, nodes.data(), &node_count));
        for (auto node : nodes) {
            cudaGraphNodeType ntype{};
            check_cuda(cudaGraphNodeGetType(node, &ntype));
            check(ntype != cudaGraphNodeTypeMemAlloc && ntype != cudaGraphNodeTypeMemFree,
                  "FITQ expert graph capture inserted allocation/free node");
        }
        check_cuda(cudaGraphInstantiate(&exec, graph, 0));
        for (int i = 0; i < 2; ++i) {
            poison();
            check_cuda(cudaGraphLaunch(exec, cudaStreamPerThread));
            check_cuda(cudaStreamSynchronize(cudaStreamPerThread));
            check(same(eg.get(A * ff), expected[0]) && same(eu.get(A * ff), expected[1]) &&
                  same(ed.get(A * hidden), expected[2]), "FITQ graph replay differs from decode");
        }
        check_cuda(cudaGraphExecDestroy(exec));
        check_cuda(cudaGraphDestroy(graph));
    }
    for (int p = 0; p < 3; ++p) {
        const int rows = p == 2 ? hidden : ff, cols = p == 2 ? ff : hidden;
        Device<float> in(n * cols), out(n * rows);
        for (int e = 0; e < experts; ++e) {
            auto raw = data[e][p];
            Payload payload({raw.data(), raw.size()});
            auto hdr = payload.hdr;
            const auto used = sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes + hdr.out_sign_bytes + hdr.stream_bytes;
            raw.resize(used);
            hdr.slot_bytes = 0;
            std::memcpy(raw.data(), &hdr, sizeof hdr);
            Device<char> storage(used + 15);
            const auto * dense = weight_format(GGML_FITQ_T2 + hdr.code);
            const auto m = dense->load(raw, rows, cols, [&](const void * from, size_t b) {
                storage.put({static_cast<const char *>(from), b});
                return storage.p;
            }, nullptr);
            std::vector<float> token(size_t(n) * cols);
            std::vector<int> matching;
            for (int a = 0; a < A; ++a) if (ids[a] == e) {
                const int t = a / experts;
                matching.push_back(a);
                for (int c = 0; c < cols; ++c)
                    token[t * cols + c] = p == 2 ? __half2float(half[a * cols + c]) : x[t * cols + c];
            }
            in.put(token);
            dense->project_a8(m, in.p, out.p, tqllm::A8OutMode::F32, n, nullptr);
            const auto result = out.get(n * rows);
            for (int a : matching)
                check(same(std::span(expected[p]).subspan(a * rows, rows),
                           std::span(result).subspan((a / experts) * rows, rows)), "FITQ routed/dense output differs");
        }
    }
    std::puts("fitq-expert-bank: five mixed pairs, 35 tokens; decode, dedup, fused MoE, graph replay and 32-column tiles match dense bit for bit");

    char * packed = nullptr;
    check_cuda(cudaMallocHost(&packed, experts * bytes));
    std::unique_ptr<char, decltype(&cudaFreeHost)> packed_owner(packed, cudaFreeHost);
    for (int e = 0; e < experts; ++e) {
        size_t off = e * bytes;
        for (const auto & part : repack_expert(source(0, e), hidden, ff, false)) {
            if (!part.empty()) std::memcpy(packed + off, part.data(), part.size());
            off += part.size();
        }
        check(off == (e + 1) * bytes, "packed expert differs from slot stride");
    }
    cudaStream_t miss;
    check_cuda(cudaStreamCreateWithFlags(&miss, cudaStreamNonBlocking));
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> miss_owner(miss, cudaStreamDestroy);
    MixedExpertCache split(1, experts, hidden, ff, 2, 16u << 20, source, nullptr);
    split.set_prepacked([&](int, int e) { return packed + size_t(e) * bytes; }, true);
    split.set_miss_stream(miss);
    check(split.split(), "FITQ split cache not enabled");
    auto step = [&](int a, int b, bool first) {
        const auto mapped = split.prepare(0, {a, b});
        const auto & missed = split.last_missed();
        check(missed[0] == first && missed[1], "unexpected FITQ hit/miss split");
        const A8ExpertRoutes route{dev_slots.p, nullptr, nullptr, 1, 2};
        if (!first) {
            dev_slots.put(std::array{mapped[0], -1});
            products(split, route);
        }
        split.wait_misses();
        dev_slots.put(first ? std::array{mapped[0], mapped[1]} : std::array{-1, mapped[1]});
        wf->expert_gateup_a8(split.gate(), split.up(), ff, dx.p, route, {eg.p}, {eu.p}, false, nullptr);
        const auto result = eg.get(2 * ff);
        check(same(std::span(result).first(ff), std::span(expected[0]).subspan(a * ff, ff)) &&
              same(std::span(result).subspan(ff), std::span(expected[0]).subspan(b * ff, ff)), "FITQ split/rebuild produced stale slots");
    };
    step(0, 1, true);
    step(0, 2, false);
    check(split.stats().evictions == 1, "FITQ cache did not evict");
    step(0, 1, false);
    split.release_bank(0);
    step(3, 4, true);
    std::puts("fitq-expert-bank: split hits/misses, eviction, refill and release/prepare passed");
}

std::vector<char> build_real_slot(const fitq::File & reader, const fitq::Record & rec,
                                  size_t row0, size_t rows, size_t slot_bytes) {
    FitqMat hdr{};
    hdr.code = fitq_code_of(rec);
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(rec.shape.at(1));
    hdr.rot_in_log2 = uint8_t(std::countr_zero(rec.rot_in));
    hdr.rot_out_log2 = uint8_t(std::countr_zero(rec.rot_out));
    const auto sign = rec.sign_in ? reader.record(*rec.sign_in).part("bits") : fitq::Bytes{};
    const auto out_sign = rec.rot_out > 1 ? rec.part("out_signs") : fitq::Bytes{};
    hdr.flags = uint8_t((sign.empty() ? 0 : 2) | (out_sign.empty() ? 0 : 1));
    hdr.sign_bytes = uint32_t(sign.size());
    hdr.row_scale_bytes = uint32_t(2 * rows);
    hdr.out_sign_bytes = uint32_t(out_sign.empty() ? 0 : rows / 8);
    const auto stream = rec.part(hdr.code == kFitqCodePlain8 ? "u8" : "streams");
    const size_t stride = stream.size() / rec.shape.at(0);
    hdr.stream_bytes = uint32_t(rows * stride);
    hdr.slot_bytes = uint32_t(slot_bytes);
    hdr.unit = rec.unit;
    hdr.centre = rec.centre;
    std::vector<char> out(slot_bytes, 0);
    size_t at = 0;
    auto put = [&](const void * src, size_t n) {
        if (n) std::memcpy(out.data() + at, src, n);
        at += n;
    };
    put(&hdr, sizeof hdr);
    put(sign.data(), sign.size());
    const auto scales = rec.part("s_row").subspan(2 * row0, 2 * rows);
    put(scales.data(), scales.size());
    if (!out_sign.empty()) {
        const auto os = out_sign.subspan(row0 / 8, rows / 8);
        put(os.data(), os.size());
    }
    const auto st = stream.subspan(row0 * stride, rows * stride);
    put(st.data(), st.size());
    check(at <= slot_bytes, "real FITQ expert slot overflow");
    return out;
}

void check_shared_gate_oracle(const fitq::File & reader, MixedExpertCache & cache,
                              const fs::path & golden, int h, int inner) {
    const auto * wf = expert_weight_format(GGML_FITQ_EXPS);
    const auto & rec0 = reader.record("model.language_model.layers.0.mlp.experts.0.gate_up");
    const auto sign_bits = reader.record(*rec0.sign_in).part("bits");
    FitqSlot sign_hdr{};
    sign_hdr.cols = uint32_t(h);
    sign_hdr.rot_in_log2 = uint8_t(std::countr_zero(rec0.rot_in));
    sign_hdr.sign_bytes = uint32_t(sign_bits.size());
    std::vector<char> host_signs(sizeof sign_hdr + sign_bits.size());
    std::memcpy(host_signs.data(), &sign_hdr, sizeof sign_hdr);
    std::memcpy(host_signs.data() + sizeof sign_hdr, sign_bits.data(), sign_bits.size());

    const std::string a8 = "a8__moe_l0_experts_0_160__";
    const auto bits = read<uint16_t>(golden / (a8 + "shared.x.bf16.bin"));
    std::vector<float> input(bits.size());
    std::transform(bits.begin(), bits.end(), input.begin(), bf16);
    Device<float> x(h), eg(2 * inner), eu(2 * inner);
    Device<int> slots(2), dg(2 * inner), du(2 * inner);
    x.put(input);
    const auto s0 = cache.prepare(0, {0, 160});
    slots.put(s0);
    const A8ExpertRoutes routes{slots.p, nullptr, nullptr, 1, 2};
    const auto sums = read<int>(golden / (a8 + "shared.sum_a_seg128.i32.bin"));
    const int bias = 128 * std::accumulate(sums.begin(), sums.end(), 0);

    Device<char> dev_signs(host_signs.size());
    Upload up_signs = [&](const void * src, size_t bytes) -> const void * {
        check(bytes <= host_signs.size(), "shared input descriptor larger than sign buffer");
        dev_signs.put({static_cast<const char *>(src), bytes});
        return dev_signs.p;
    };
    Device<char> shared_buf(wf->a8_act_bytes(h, 1));
    const A8Act shared_act = wf->a8_act_view(shared_buf.p, h, 1);

    size_t changed_integer = 0, changed_output = 0;
    for (const bool zero_signs : {false, true}) {
        auto desc = host_signs;
        if (zero_signs) std::fill(desc.begin() + sizeof sign_hdr, desc.end(), char(0));
        const Mat signs_mat = wf->load_a8_input(desc, h, up_signs, nullptr);
        wf->act_a8(signs_mat, x.p, 1, h, shared_act, nullptr);
        for (auto * y : {eg.p, eu.p}) check_cuda(cudaMemset(y, 0xff, 2 * inner * sizeof(float)));
        for (auto * d : {dg.p, du.p}) check_cuda(cudaMemset(d, 0, 2 * inner * sizeof(int)));
        wf->expert_gateup_a8(cache.gate(), cache.up(), inner, x.p, routes,
                             {eg.p, dg.p}, {eu.p, du.p}, false, nullptr, nullptr, shared_act);
        const std::array values{eg.get(2 * inner), eu.get(2 * inner)};
        const std::array dots{dg.get(2 * inner), du.get(2 * inner)};
        for (int a = 0; a < 2; ++a) {
            const int expert = a * 160;
            const auto stem = a8 + "e" + std::to_string(expert) + "__gate_up";
            const auto oracle = read<float>(golden / (stem + ".y.f32.bin"));
            const auto acc = read<int>(golden / (stem + ".acc.i32.bin"));
            check(oracle.size() == size_t(2 * inner) && acc.size() == oracle.size(), stem + ": oracle dimensions");
            const double peak = std::abs(*std::max_element(oracle.begin(), oracle.end(),
                [](float u, float v) { return std::abs(u) < std::abs(v); }));
            double error = 0;
            for (int p = 0; p < 2; ++p) {
                for (int r = 0; r < inner; ++r) {
                    const bool exact = dots[p][a * inner + r] + bias == acc[p * inner + r];
                    const auto value = values[p][a * inner + r];
                    check(std::isfinite(value), stem + ": non-finite result");
                    const double diff = std::abs(double(value) - oracle[p * inner + r]);
                    if (zero_signs) {
                        changed_integer += !exact;
                        changed_output += diff > 7e-7 * peak;
                    } else {
                        check(exact, stem + ": shared integer product");
                        error = std::max(error, diff);
                    }
                }
            }
            if (!zero_signs) {
                check(error <= 7e-7 * peak, stem + ": shared FP32 epilogue");
                std::printf("L0 e%d shared gate_up: integer bit-exact, FP32 %.3g max/peak\n", expert, error / peak);
            }
        }
    }
    check(changed_integer > 0 && changed_output > 0, "zeroed L0 shared signs must fail the golden comparison");
    std::printf("L0 zeroed shared signs rejected by oracle: %zu integer dots, %zu FP32 rows differ\n",
                changed_integer, changed_output);

    // Restore clean L0 signs and verify fused ff=512 (rot_in=512) MoE + dedup matches the 3-step BF16 path bit-for-bit.
    const Mat clean_signs = wf->load_a8_input(host_signs, h, up_signs, nullptr);
    wf->act_a8(clean_signs, x.p, 1, h, shared_act, nullptr);
    constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
    std::vector<int> h_dedup(2 * DS, -1);
    for (int i = 0; i < 2; ++i) {
        h_dedup[i * DS] = s0[i]; h_dedup[i * DS + 1] = 1;
        h_dedup[i * DS + 2] = 0; h_dedup[i * DS + 2 + DC] = i;
    }
    Device<int> d_dedup(h_dedup.size());
    d_dedup.put(h_dedup);
    Device<__nv_bfloat16> ref_g(2 * inner), ref_u(2 * inner), ref_ed(2 * h), fused_ed(2 * h);
    Device<__half> ref_ax(2 * inner);
    const A8ExpertRoutes flat_r{slots.p, nullptr, nullptr, 1, 2};
    const A8ExpertRoutes dedup_r{slots.p, nullptr, nullptr, 1, 2, 0, 0, d_dedup.p, 2};
    wf->expert_gateup_a8(cache.gate(), cache.up(), inner, x.p, flat_r, {ref_g.p}, {ref_u.p}, true, nullptr, nullptr, shared_act);
    run_swiglu_bf16_h(ref_g.p, ref_u.p, ref_ax.p, size_t(2) * inner);
    wf->expert_down_a8(cache.down(), h, ref_ax.p, flat_r, {ref_ed.p}, true, nullptr);
    const auto exp_ed = ref_ed.get(2 * h);
    for (const auto & r : {flat_r, dedup_r}) {
        check_cuda(cudaMemset(fused_ed.p, 0xff, 2 * h * sizeof(__nv_bfloat16)));
        wf->expert_moe_a8_fused(cache.gate(), cache.up(), cache.down(), inner, h, x.p, r, fused_ed.p,
                                nullptr, nullptr, nullptr, shared_act, nullptr);
        const auto got_ed = fused_ed.get(2 * h);
        check(std::memcmp(got_ed.data(), exp_ed.data(), exp_ed.size() * sizeof(__nv_bfloat16)) == 0,
              "L0 fused ff=512 MoE output differs from 3-step reference");
    }
    std::puts("L0 fused ff=512 MoE (flat + dedup) matches 3-step BF16 reference bit-for-bit");
}

void check_goldens(MixedExpertCache & cache, const MixedExpertCache::Source & source, const fs::path & golden,
                   int h, int inner) {
    const auto * wf = expert_weight_format(GGML_FITQ_EXPS);
    auto file = [&](const std::string & stem, const char * suffix) { return golden / (stem + suffix); };
    Device<float> x(h), eg(2 * inner), eu(2 * inner), ed(2 * h);
    Device<int> slots(2), dg(2 * inner), du(2 * inner), dd(2 * h);
    Device<__half> ax(2 * inner);
    const std::string a8 = "a8__moe_l0_experts_0_160__";
    auto from_bits = [&](const std::string & stem, const char * suffix) {
        const auto bits = read<uint16_t>(file(stem, suffix));
        std::vector<float> out(bits.size());
        std::transform(bits.begin(), bits.end(), out.begin(), bf16);
        return out;
    };
    slots.put(cache.prepare(0, {0, 160}));
    std::vector<__half> down_x(2 * inner);
    const A8ExpertRoutes pair{slots.p, nullptr, nullptr, 1, 2};
    for (int a = 0; a < 2; ++a) {
        const int e = a * 160;
        const auto input = from_bits(a8 + "e" + std::to_string(e) + "__down", ".in.bf16.bin");
        check(input.size() == size_t(inner), "golden down input shape");
        std::transform(input.begin(), input.end(), down_x.begin() + a * inner, [](float v) { return __float2half_rn(v); });
    }
    ax.put(down_x);
    wf->expert_down_a8(cache.down(), h, ax.p, pair, {ed.p, dd.p}, false, nullptr);
    const auto values = ed.get(2 * h);
    const auto dots = dd.get(2 * h);
    for (int a = 0; a < 2; ++a) {
        const int e = a * 160;
        const auto stem = a8 + "e" + std::to_string(e) + "__down";
        const auto expected = read<float>(file(stem, ".y.f32.bin"));
        const auto acc = read<int>(file(stem, ".acc.i32.bin"));
        const auto sums = read<int>(file(stem, ".sum_a_seg128.i32.bin"));
        const int bias = 128 * std::accumulate(sums.begin(), sums.end(), 0);
        for (int r = 0; r < h; ++r)
            check(dots[a * h + r] + bias == acc.at(r), stem + ": integer product");
        double relative;
        require_relative(std::span(values).subspan(a * h, h), expected, 7e-7, stem, &relative);
        std::printf("L0 e%d down: integer bit-exact, FP32 %.3g max/peak\n", e, relative);
    }

    for (const auto [layer, expert, down] : {std::tuple{14, 153, false}, std::tuple{1, 102, true}}) {
        const auto stem = "model__language_model__layers__" + std::to_string(layer) + "__mlp__experts__" +
                          std::to_string(expert) + (down ? "__down" : "__gate_up");
        const auto sign_stem = "L" + std::to_string(layer) + "__in__mlp__experts__" +
                               (down ? std::to_string(expert) + "__down" : "gate_up");
        const auto q = read<uint8_t>(file(stem, ".q.u8.bin"));
        const auto scales = read<uint8_t>(file(stem, ".s_row.f16.bin"));
        const auto signs = read<uint8_t>(file(sign_stem, ".bits.raw.bin"));
        const auto out_signs = read<uint8_t>(file(stem, ".out_signs.raw.bin"));
        const auto raw = source(layer, expert);
        const int rows = down ? h : inner, cols = down ? inner : h;
        auto input = inputs(cols);
        slots.put(cache.prepare(layer, {expert}));
        const A8ExpertRoutes one{slots.p, nullptr, nullptr, 1, 1};
        if (down) {
            down_x.resize(cols);
            for (int c = 0; c < cols; ++c) {
                down_x[c] = __float2half_rn(input[c]);
                input[c] = __half2float(down_x[c]);
            }
            ax.put(down_x);
            wf->expert_down_a8(cache.down(), rows, ax.p, one, {ed.p, dd.p}, false, nullptr);
        } else {
            x.put(input);
            wf->expert_gateup_a8(cache.gate(), cache.up(), rows, x.p, one, {eg.p, dg.p}, {eu.p, du.p}, false, nullptr);
        }
        const auto act = activate_cpu(input, cols, signs);
        double error = 0;
        constexpr int block = 128;
        check(scales.size() == 4 * block && q.size() == size_t(2 * block) * cols, stem + ": sampled row shapes");
        for (int sample = 0; sample < 2; ++sample) {
            const int p = down ? 2 : sample;
            const int offset = sample ? rows - block : 0;
            const int sign_offset = !down && sample ? inner + offset : offset;
            Payload payload({raw[p].bytes.data, raw[p].bytes.size});
            payload.scales = std::span(scales).subspan(2 * sample * block, 2 * block);
            const auto weights = std::span(q).subspan(size_t(sample * block) * cols, size_t(block) * cols);
            std::vector<uint8_t> sign_rows(block);
            fitq::unpack_signs(std::span(out_signs).subspan(sign_offset / 8, block / 8), sign_rows);
            const auto expected = reference(payload, weights, act, block, cols, sign_rows);
            const auto actual = (down ? ed : sample == 0 ? eg : eu).get(rows);
            double relative;
            require_relative(std::span(actual).subspan(offset, block), expected, 7e-7, stem, &relative);
            error = std::max(error, relative);
            const auto integer = (down ? dd : sample == 0 ? dg : du).get(rows);
            for (int r = 0; r < block; ++r) {
                int dot = 0;
                for (int c = 0; c < cols; ++c) dot += (int(weights[r * cols + c]) - 128) * act.q[c];
                check(integer[offset + r] == dot, stem + ": integer product");
            }
        }
        std::printf("L%d e%d %s (256 sampled rows): integer bit-exact, FP32 %.3g max/peak\n",
                    layer, expert, down ? "down" : "gate_up", error);
    }
}

void check_real_bank(const char * dir, const char * oracle) {
    const fitq::File reader(dir);
    constexpr int layers = 40, count = 256;
    constexpr double oracle_gib = 16.5665;
    const auto & r0 = reader.record("model.language_model.layers.0.mlp.experts.0.gate_up");
    const int inner = int(r0.shape.at(0) / 2), h = int(r0.shape.at(1));
    std::array<std::array<size_t, 2>, layers> slot_sizes{};
    for (int l = 0; l < layers; ++l) {
        const auto prefix = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
        size_t max_gu = 0, max_dn = 0;
        for (int e = 0; e < count; ++e) {
            const auto & gu = reader.record(prefix + std::to_string(e) + ".gate_up");
            const auto & dn = reader.record(prefix + std::to_string(e) + ".down");
            auto half_bytes = [&](const fitq::Record & r, size_t div) {
                const bool plain8 = r.kind == "plain8";
                const size_t stream_bytes = r.part(plain8 ? "u8" : "streams").size() / div;
                size_t prefix = sizeof(FitqMat) + (r.sign_in ? reader.record(*r.sign_in).part("bits").size() : 0) +
                                r.part("s_row").size() / div +
                                (r.rot_out > 1 ? r.part("out_signs").size() / div : 0);
                return ((prefix + 15) & ~size_t(15)) + stream_bytes;
            };
            max_gu = std::max(max_gu, half_bytes(gu, 2));
            max_dn = std::max(max_dn, half_bytes(dn, 1));
        }
        slot_sizes[size_t(l)][0] = (max_gu + 63) & ~size_t(63);
        slot_sizes[size_t(l)][1] = (max_dn + 63) & ~size_t(63);
    }
    const MixedExpertCache::Source source = [&](int layer, int expert) {
        const auto prefix = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts." +
                            std::to_string(expert) + ".";
        const auto & gu = reader.record(prefix + "gate_up");
        const auto & dn = reader.record(prefix + "down");
        auto make_owned = [](std::vector<char> v) -> ExpertPayload {
            auto owner = std::make_shared<std::vector<char>>(std::move(v));
            return {GGML_FITQ_EXPS, {owner->data(), owner->size()}, owner};
        };
        return std::array<ExpertPayload, 3>{
            make_owned(build_real_slot(reader, gu, 0, size_t(inner), slot_sizes[size_t(layer)][0])),
            make_owned(build_real_slot(reader, gu, size_t(inner), size_t(inner), slot_sizes[size_t(layer)][0])),
            make_owned(build_real_slot(reader, dn, 0, size_t(h), slot_sizes[size_t(layer)][1])),
        };
    };
    constexpr size_t gib = size_t(1) << 30;
    MixedExpertCache cache(layers, count, h, inner, count, 18 * gib, source, nullptr);
    std::vector<int> all(count);
    std::iota(all.begin(), all.end(), 0);
    size_t bytes = 0;
    for (int l = 0; l < layers; ++l) {
        cache.prepare(l, all);
        bytes += count * cache.bank_layout(l).block;
    }
    check_cuda(cudaDeviceSynchronize());
    for (int l = 0; l < layers; ++l) {
        std::vector<int> slots;
        check(cache.full_bank(l, slots) && slots.size() == count, "FITQ layer is not fully resident");
    }
    const double measured = double(bytes) / gib;
    check(cache.stats().device_bytes == bytes && cache.stats().evictions == 0 &&
          std::abs(measured - oracle_gib) < 0.01 * oracle_gib, "FITQ resident bank byte count");
    std::printf("FITQ resident: %d x %d experts, %.4f GiB (%zu bytes), oracle %.4f GiB\n", layers, count, measured, bytes, oracle_gib);
    if (oracle && *oracle) {
        const auto golden = fs::path(oracle) / "golden";
        check_shared_gate_oracle(reader, cache, golden, h, inner);
        check_goldens(cache, source, golden, h, inner);
    } else std::puts("FITQ_GOLDEN_DIR unset or empty: golden expert products skipped");
}
void check_edge_shapes() {
    const auto * wf = expert_weight_format(GGML_FITQ_EXPS);
    // Null slot pointer and unsupported fused ff dimensions must fail cleanly.
    bool threw_null = false;
    try { wf->validate_expert_slot(nullptr, 64, 16, 16); } catch (const std::runtime_error &) { threw_null = true; }
    check(threw_null, "validate_expert_slot did not refuse nullptr");

    // Regression: hidden = 96 puts row scales at 4 mod 8 (sign_bytes = 12) and ff = 1536 uses 12 warps (> 8) in fused MoE.
    constexpr int edge_h = 96, edge_ff = 1536, edge_e = 2;
    std::array<std::array<std::vector<char>, 3>, edge_e> data;
    for (int e = 0; e < edge_e; ++e) {
        data[e][0] = expert_payload(2 + e, 4, edge_ff, edge_h, 10 + e);
        data[e][1] = expert_payload(3 + e, 4, edge_ff, edge_h, 20 + e);
        data[e][2] = expert_payload(4 + e, 5, edge_h, edge_ff, 30 + e);
    }
    auto source = [&](int, int id) {
        std::array<ExpertPayload, 3> out{};
        for (int p = 0; p < 3; ++p) out[p] = {GGML_FITQ_EXPS, {data[id][p].data(), data[id][p].size()}};
        return out;
    };
    MixedExpertCache cache(1, edge_e, edge_h, edge_ff, edge_e, 16u << 20, source, nullptr);
    const auto slots = cache.prepare(0, {0, 1});
    Device<int> dev_slots(2), counts(edge_e), groups(2);
    dev_slots.put(slots);
    std::vector<int> count(edge_e, 0), grouped(2, 0);
    for (int a = 0; a < 2; ++a) grouped[slots[a] + count[slots[a]]++] = a;
    counts.put(count); groups.put(grouped);

    Device<float> dx(edge_h);
    dx.put(inputs(edge_h));
    Device<__nv_bfloat16> ref_g(2 * edge_ff), ref_u(2 * edge_ff), wide_g(2 * edge_ff), wide_u(2 * edge_ff);
    Device<__nv_bfloat16> ref_ed(2 * edge_h), wide_ed(2 * edge_h), fused_ed(2 * edge_h);
    Device<__half> ref_ax(2 * edge_ff);
    const A8ExpertRoutes flat{dev_slots.p, nullptr, nullptr, 1, 2};
    const A8ExpertRoutes wide{nullptr, counts.p, groups.p, 1, 2, edge_e, 1};

    wf->expert_gateup_a8(cache.gate(), cache.up(), edge_ff, dx.p, flat, {ref_g.p}, {ref_u.p}, true, nullptr);
    run_swiglu_bf16_h(ref_g.p, ref_u.p, ref_ax.p, size_t(2) * edge_ff);
    wf->expert_down_a8(cache.down(), edge_h, ref_ax.p, flat, {ref_ed.p}, true, nullptr);

    wf->expert_gateup_a8(cache.gate(), cache.up(), edge_ff, dx.p, wide, {wide_g.p}, {wide_u.p}, true, nullptr);
    wf->expert_down_a8(cache.down(), edge_h, ref_ax.p, wide, {wide_ed.p}, true, nullptr);

    check_cuda(cudaMemset(fused_ed.p, 0xff, 2 * edge_h * sizeof(__nv_bfloat16)));
    wf->expert_moe_a8_fused(cache.gate(), cache.up(), cache.down(), edge_ff, edge_h, dx.p, flat, fused_ed.p,
                            nullptr, nullptr, nullptr, {}, nullptr);
    check_cuda(cudaDeviceSynchronize());

    const auto exp_g = ref_g.get(2 * edge_ff), got_wg = wide_g.get(2 * edge_ff);
    const auto exp_ed = ref_ed.get(2 * edge_h), got_wed = wide_ed.get(2 * edge_h), got_fed = fused_ed.get(2 * edge_h);
    check(std::memcmp(exp_g.data(), got_wg.data(), exp_g.size() * sizeof(__nv_bfloat16)) == 0 &&
          std::memcmp(exp_ed.data(), got_wed.data(), exp_ed.size() * sizeof(__nv_bfloat16)) == 0,
          "FITQ edge shape (hidden=96, ff=1536) wide prefill differs from decode");
    check(std::memcmp(exp_ed.data(), got_fed.data(), exp_ed.size() * sizeof(__nv_bfloat16)) == 0,
          "FITQ edge shape (hidden=96, ff=1536) fused MoE differs from 3-step reference");

    bool threw_ff = false;
    try {
        wf->expert_moe_a8_fused(cache.gate(), cache.up(), cache.down(), 96, edge_h, dx.p, flat, fused_ed.p,
                                nullptr, nullptr, nullptr, {}, nullptr);
    } catch (const std::invalid_argument &) { threw_ff = true; }
    check(threw_ff, "expert_moe_a8_fused did not refuse ff=96");

    // Empty/zero grouped routes must be a clean no-op without CUDA launch errors.
    const A8ExpertRoutes empty_grouped{nullptr, counts.p, groups.p, 1, 2, 0, 1};
    wf->expert_gateup_a8(cache.gate(), cache.up(), edge_ff, dx.p, empty_grouped, {wide_g.p}, {wide_u.p}, true, nullptr);
    check_cuda(cudaDeviceSynchronize());
    std::puts("fitq-expert-bank: edge shapes (hidden=96 4B-aligned scales, ff=1536 12-warp fused MoE, bounds) passed");
}

void check_review_regressions() {
    const auto * wf = expert_weight_format(GGML_FITQ_EXPS);

    // 1. Identity-rotation expert slot (rot_in_log2 == 0) must be refused at admission (FITQ section 9.2 requires A16).
    {
        auto raw = expert_payload(4, 4, ff, hidden, 7);
        FitqMat hdr{};
        std::memcpy(&hdr, raw.data(), sizeof hdr);
        const size_t old_prefix = sizeof hdr + hdr.sign_bytes;
        const size_t rest = raw.size() - old_prefix;
        hdr.rot_in_log2 = 0;
        hdr.flags &= ~uint8_t(2);
        hdr.sign_bytes = 0;
        const size_t new_prefix = sizeof hdr + hdr.row_scale_bytes + hdr.out_sign_bytes;
        const size_t aligned_prefix = (new_prefix + 15) & ~size_t(15);
        hdr.slot_bytes = uint32_t((aligned_prefix + hdr.stream_bytes + 63) & ~size_t(63));
        std::vector<char> id_slot(hdr.slot_bytes, 0);
        std::memcpy(id_slot.data(), &hdr, sizeof hdr);
        std::memcpy(id_slot.data() + sizeof hdr, raw.data() + old_prefix,
                    std::min(rest, id_slot.size() - sizeof hdr));

        bool threw_validate = false;
        try { wf->validate_expert_slot(id_slot.data(), id_slot.size(), ff, hidden); }
        catch (const std::runtime_error & e) { threw_validate = std::string(e.what()).find("rot_in_log2") != std::string::npos; }
        check(threw_validate, "validate_expert_slot did not refuse identity-rotation expert");

        bool threw_load = false;
        Upload noop = [](const void *, size_t) -> const void * { return nullptr; };
        try { (void) wf->load(id_slot, ff, hidden, noop, nullptr); }
        catch (const std::runtime_error & e) { threw_load = std::string(e.what()).find("rot_in_log2") != std::string::npos; }
        check(threw_load, "load did not refuse identity-rotation expert");
    }

    // Build a 4-expert FITQ bank with shared gate/up input signs for the remaining regressions.
    constexpr int reg_e = 4;
    std::array<std::array<std::vector<char>, 3>, reg_e> data;
    for (int e = 0; e < reg_e; ++e) {
        data[e][0] = expert_payload(2 + e, 6, ff, hidden, 100 + e);
        data[e][1] = expert_payload(2 + e, 6, ff, hidden, 200 + e);
        data[e][2] = expert_payload(6 - e, 6, hidden, ff, 300 + e);
        // Share expert 0's gate input signs across all experts' gate & up slots.
        const FitqMat * h0 = reinterpret_cast<const FitqMat *>(data[0][0].data());
        std::memcpy(data[e][0].data() + sizeof(FitqMat), data[0][0].data() + sizeof(FitqMat), h0->sign_bytes);
        std::memcpy(data[e][1].data() + sizeof(FitqMat), data[0][0].data() + sizeof(FitqMat), h0->sign_bytes);
    }
    auto source = [&](int, int id) {
        std::array<ExpertPayload, 3> out{};
        for (int p = 0; p < 3; ++p) out[p] = {GGML_FITQ_EXPS, {data[id][p].data(), data[id][p].size()}};
        return out;
    };
    MixedExpertCache cache(1, reg_e, hidden, ff, reg_e, 16u << 20, source, nullptr);
    const auto slots = cache.prepare(0, {0, 1, 2, 3});

    // 2. Partial wave with late global assignment ID via expert_gemm must match flat expert_matvec without OOB scratch write.
    {
        constexpr int tokens = 6, topk = 4, total_a = tokens * topk;
        const int late_a = total_a - 1;  // 23, far beyond wave capacity = 1
        const auto x_f = inputs(size_t(total_a) * hidden);
        std::vector<__half> x_h(x_f.size());
        std::transform(x_f.begin(), x_f.end(), x_h.begin(), [](float v) { return __float2half_rn(v); });
        Device<__half> dx(x_h.size());
        dx.put(x_h);
        std::vector<int> flat_slots(total_a, -1);
        flat_slots[late_a] = slots[1];
        Device<int> d_flat(total_a);
        d_flat.put(flat_slots);
        // 1-entry partial wave across 2 slots: slot 0 has 0 entries, slot 1 has 1 entry (global ID = 23).
        const std::array<int, 2> wave_counts{0, 1};
        const std::array<int, 2> wave_groups{-1, late_a};
        Device<int> d_counts(2), d_groups(2);
        d_counts.put(wave_counts);
        d_groups.put(wave_groups);

        Device<__nv_bfloat16> y_flat(size_t(total_a) * ff), y_wave(size_t(total_a) * ff);
        for (const bool per_assignment : {false, true}) {
            check_cuda(cudaMemset(y_flat.p, 0x5a, size_t(total_a) * ff * sizeof(__nv_bfloat16)));
            check_cuda(cudaMemset(y_wave.p, 0x5a, size_t(total_a) * ff * sizeof(__nv_bfloat16)));
            wf->expert_matvec(cache.gate(), dx.p, y_flat.p, ff, d_flat.p, tokens, topk, per_assignment, nullptr);
            check(wf->expert_gemm(cache.gate(), dx.p, y_wave.p, ff, d_counts.p, d_groups.p,
                                  1, 2, topk, per_assignment, nullptr),
                  "FITQ expert_gemm returned false");
            check_cuda(cudaDeviceSynchronize());
            const auto got_flat = y_flat.get(size_t(total_a) * ff);
            const auto got_wave = y_wave.get(size_t(total_a) * ff);
            check(std::memcmp(got_flat.data(), got_wave.data(), got_flat.size() * sizeof(__nv_bfloat16)) == 0,
                  "partial wave with late global assignment ID differs from flat expert_matvec");
        }
    }

    // 3. Public load_a8_input path works without hand-assembling Mat, and act_a8 rejects a bank descriptor.
    {
        Device<float> dx(hidden), eg_ref(2 * ff), eu_ref(2 * ff), eg_sh(2 * ff), eu_sh(2 * ff);
        dx.put(inputs(hidden));
        Device<int> d_slots(2);
        d_slots.put(std::array{slots[0], slots[1]});
        const A8ExpertRoutes routes{d_slots.p, nullptr, nullptr, 1, 2};
        wf->expert_gateup_a8(cache.gate(), cache.up(), ff, dx.p, routes, {eg_ref.p}, {eu_ref.p}, false, nullptr);

        Device<char> shared_buf(wf->a8_act_bytes(hidden, 1));
        const A8Act shared_act = wf->a8_act_view(shared_buf.p, hidden, 1);

        bool refused_bank = false;
        try { wf->act_a8(cache.gate(), dx.p, 1, hidden, shared_act, nullptr); }
        catch (const std::runtime_error &) { refused_bank = true; }
        check(refused_bank, "FitqExperts::act_a8 did not reject a bank Mat");

        Device<char> desc_dev(data[0][0].size());
        Upload up_desc = [&](const void * src, size_t n) -> const void * {
            desc_dev.put({static_cast<const char *>(src), n});
            return desc_dev.p;
        };
        const Mat input_desc = wf->load_a8_input(data[0][0], hidden, up_desc, nullptr);
        wf->act_a8(input_desc, dx.p, 1, hidden, shared_act, nullptr);
        wf->expert_gateup_a8(cache.gate(), cache.up(), ff, dx.p, routes, {eg_sh.p}, {eu_sh.p}, false, nullptr,
                             nullptr, shared_act);
        check_cuda(cudaDeviceSynchronize());
        const auto r_g = eg_ref.get(2 * ff), s_g = eg_sh.get(2 * ff);
        const auto r_u = eu_ref.get(2 * ff), s_u = eu_sh.get(2 * ff);
        check(std::memcmp(r_g.data(), s_g.data(), r_g.size() * sizeof(float)) == 0 &&
              std::memcmp(r_u.data(), s_u.data(), r_u.size() * sizeof(float)) == 0,
              "load_a8_input shared activation differs from per-slot activation");
    }

    // 4. MixedExpertCache::prepare must resolve s.prepacked(layer, id) once per miss.
    {
        const size_t ebytes = data[0][0].size() + data[0][1].size() + data[0][2].size();
        char * packed = nullptr;
        check_cuda(cudaMallocHost(&packed, reg_e * ebytes));
        std::unique_ptr<char, decltype(&cudaFreeHost)> packed_owner(packed, cudaFreeHost);
        for (int e = 0; e < reg_e; ++e) {
            size_t off = e * ebytes;
            for (const auto & part : repack_expert(source(0, e), hidden, ff, false)) {
                if (!part.empty()) std::memcpy(packed + off, part.data(), part.size());
                off += part.size();
            }
        }
        std::array<int, reg_e> lookup_calls{};
        MixedExpertCache once_cache(1, reg_e, hidden, ff, reg_e, 16u << 20, source, nullptr);
        once_cache.set_prepacked([&](int, int e) -> const char * {
            // Return valid bytes only on the first lookup; a second lookup returns nullptr.
            return lookup_calls[size_t(e)]++ == 0 ? (packed + size_t(e) * ebytes) : nullptr;
        }, true);
        const auto s01 = once_cache.prepare(0, {0, 1});
        const auto s23 = once_cache.prepare(0, {2, 3});
        check_cuda(cudaDeviceSynchronize());
        for (int e = 0; e < reg_e; ++e) check(lookup_calls[size_t(e)] == 1, "prepacked was queried more than once per miss");
        Device<float> dx(hidden), eg_ref(2 * ff), eu_ref(2 * ff), eg_once(2 * ff), eu_once(2 * ff);
        dx.put(inputs(hidden));
        Device<int> d_ref(2), d_once(2);
        d_ref.put(std::array{slots[2], slots[3]});
        d_once.put(std::array{s23[0], s23[1]});
        wf->expert_gateup_a8(cache.gate(), cache.up(), ff, dx.p, {d_ref.p, nullptr, nullptr, 1, 2}, {eg_ref.p}, {eu_ref.p}, false, nullptr);
        wf->expert_gateup_a8(once_cache.gate(), once_cache.up(), ff, dx.p, {d_once.p, nullptr, nullptr, 1, 2}, {eg_once.p}, {eu_once.p}, false, nullptr);
        const auto a = eg_ref.get(2 * ff), b = eg_once.get(2 * ff);
        check(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
              "single-lookup prepacked cache output differs from reference");
    }

    // 5. Mixed-layer validate_slot_pack must check non-slot preceding projection strides against trusted bank layout.
    {
        const fitq_test::TempFolder temp;
        const auto path = (temp.path / "mixed.pack").string();
        const size_t q4k_bytes = size_t(ff) * (hidden / 256) * 144;
        std::vector<char> q4k_gate(q4k_bytes, 0x11);
        auto mixed_source = [&](int, int id) {
            return std::array<ExpertPayload, 3>{
                ExpertPayload{GGML_Q4_K, {q4k_gate.data(), q4k_gate.size()}},
                ExpertPayload{GGML_FITQ_EXPS, {data[id][1].data(), data[id][1].size()}},
                ExpertPayload{GGML_FITQ_EXPS, {data[id][2].data(), data[id][2].size()}},
            };
        };
        write_packed_experts(path, 1, 2, false, [&](int l, int e) {
            return repack_expert(mixed_source(l, e), hidden, ff, false);
        });
        {
            const auto pack = open_packed(path);
            try { validate_slot_pack(pack, {pack.map, pack.bytes}, 0, hidden, ff, mixed_source); }
            catch (...) { munmap(const_cast<char *>(pack.map), pack.bytes); throw; }
            munmap(const_cast<char *>(pack.map), pack.bytes);
        }
        // Shift gate stride by +64 while keeping file internally in bounds; validator must refuse.
        const auto bad_path = (temp.path / "mixed_bad.pack").string();
        write_packed_experts(bad_path, 1, 2, false, [&](int l, int e) {
            auto parts = repack_expert(mixed_source(l, e), hidden, ff, false);
            parts[0].resize(parts[0].size() + 64, 0);
            return parts;
        });
        {
            const auto pack = open_packed(bad_path);
            std::string err;
            try { validate_slot_pack(pack, {pack.map, pack.bytes}, 0, hidden, ff, mixed_source); }
            catch (const std::runtime_error & e) { err = e.what(); }
            munmap(const_cast<char *>(pack.map), pack.bytes);
            check(err.find("gate: projection stride differs") != std::string::npos,
                  "mixed-layer validate_slot_pack did not refuse mismatched non-slot gate stride: " + err);
        }
    }

    // 6. Cache-first slot creation must propagate the format-owned GPU support diagnostic (rule 14).
    {
        struct UnsupportedSlotFormat final : WeightFormat {
            const char * name() const override { return "MOCK_SLOT"; }
            Basis basis() const override { return Basis::Plain; }
            Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override { return {}; }
            void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {}
            void dequant_h(const Mat &, __half *, cudaStream_t) const override {}
            bool expert_slot_layout(uint32_t t, int, int, size_t bytes, size_t & slot) const override {
                if (t != 998) return false;
                slot = bytes;
                return true;
            }
            void check_expert_support() const override {
                throw std::runtime_error("MOCK_SLOT requires sm_80 or newer; use the TQ_XS GGUF");
            }
        };
        constexpr uint32_t kMockType = 998;
        if (!weight_format(kMockType)) register_weight_format(kMockType, std::make_unique<UnsupportedSlotFormat>());
        std::vector<char> dummy(128, 0);
        auto mock_src = [&](int, int) {
            return std::array<ExpertPayload, 3>{
                ExpertPayload{kMockType, {dummy.data(), dummy.size()}},
                ExpertPayload{kMockType, {dummy.data(), dummy.size()}},
                ExpertPayload{kMockType, {dummy.data(), dummy.size()}},
            };
        };
        MixedExpertCache mock_cache(1, 1, hidden, ff, 1, 16u << 20, mock_src, nullptr);
        std::string err;
        try { (void) mock_cache.prepare(0, {0}); }
        catch (const std::runtime_error & e) { err = e.what(); }
        check(err.find("sm_80") != std::string::npos && err.find("TQ_XS") != std::string::npos,
              "MixedExpertCache::State::create lost format-owned GPU diagnostic: " + err);
    }

    // 7. Fused MoE at maximum ff=4096 (1024 threads/block, __launch_bounds__(1024)) and fused workspace queries.
    {
        constexpr int big_h = 128, big_ff = 4096;
        std::array<std::vector<char>, 3> big_e = {
            expert_payload(4, 7, big_ff, big_h, 701),
            expert_payload(4, 7, big_ff, big_h, 702),
            expert_payload(4, 7, big_h, big_ff, 703),
        };
        auto big_src = [&](int, int) {
            return std::array<ExpertPayload, 3>{
                ExpertPayload{GGML_FITQ_EXPS, {big_e[0].data(), big_e[0].size()}},
                ExpertPayload{GGML_FITQ_EXPS, {big_e[1].data(), big_e[1].size()}},
                ExpertPayload{GGML_FITQ_EXPS, {big_e[2].data(), big_e[2].size()}},
            };
        };
        MixedExpertCache big_cache(1, 1, big_h, big_ff, 1, 32u << 20, big_src, nullptr);
        const auto big_slots = big_cache.prepare(0, {0});
        const auto bx = inputs(big_h);
        Device<float> dbx(big_h);
        dbx.put(bx);
        Device<int> dbslots(1);
        dbslots.put(std::array{big_slots[0]});
        const A8ExpertRoutes br{dbslots.p, nullptr, nullptr, 1, 1};
        const size_t g_ws_b = wf->expert_a8_act_bytes(big_h, 1, true);
        const size_t d_ws_b = wf->expert_a8_act_bytes(big_ff, 1, false);
        const size_t e_ws_b = wf->expert_moe_a8_fused_extra_bytes(big_ff, big_h, br);
        check(g_ws_b == 2 * wf->a8_act_bytes(big_h, 1) && d_ws_b == wf->a8_act_bytes(big_ff, 1) && e_ws_b > 0,
              "fused expert workspace size helpers disagree");
        Device<char> gws(g_ws_b), dws(d_ws_b), ews(e_ws_b);
        Device<__nv_bfloat16> out_fused(big_h), eg(big_ff), eu(big_ff), out_ref(big_h);
        Device<__half> ax(big_ff);
        wf->expert_moe_a8_fused(big_cache.gate(), big_cache.up(), big_cache.down(), big_ff, big_h, dbx.p, br,
                                out_fused.p, nullptr, gws.p, dws.p, {}, ews.p);
        wf->expert_gateup_a8(big_cache.gate(), big_cache.up(), big_ff, dbx.p, br, {eg.p}, {eu.p}, true, nullptr, gws.p, {}, ews.p);
        run_swiglu_bf16_h(eg.p, eu.p, ax.p, size_t(big_ff));
        wf->expert_down_a8(big_cache.down(), big_h, ax.p, br, {out_ref.p}, true, nullptr, dws.p, ews.p);
        check_cuda(cudaDeviceSynchronize());
        const auto got_f = out_fused.get(big_h), got_r = out_ref.get(big_h);
        for (int i = 0; i < big_h; ++i)
            check(bf16_bits(got_f[i]) == bf16_bits(got_r[i]), "ff=4096 fused MoE differs from 3-step reference");
    }

    // 8. Grouped prefill must clamp counts[slot] > list_stride (as moe_group_slots_k emits on overflow) without OOB.
    {
        constexpr int tokens = 2, topk = 2, total_a = tokens * topk, stride = 1;
        const auto gx = inputs(size_t(tokens) * hidden);
        Device<float> dgx(gx.size());
        dgx.put(gx);
        Device<int> d_counts(reg_e), d_groups(size_t(reg_e) * stride);
        std::vector<int> h_counts(reg_e, 0), h_groups(size_t(reg_e) * stride, 0);
        h_counts[slots[0]] = 5;  // intentionally > list_stride (1)
        h_groups[size_t(slots[0]) * stride] = 0;
        d_counts.put(h_counts);
        d_groups.put(h_groups);
        const A8ExpertRoutes overflow_r{nullptr, d_counts.p, d_groups.p, tokens, topk, reg_e, stride};
        Device<__nv_bfloat16> y_g(size_t(total_a) * ff), y_u(size_t(total_a) * ff), ref_g(ff), ref_u(ff);
        check_cuda(cudaMemset(y_g.p, 0x5a, size_t(total_a) * ff * sizeof(__nv_bfloat16)));
        check_cuda(cudaMemset(y_u.p, 0x5a, size_t(total_a) * ff * sizeof(__nv_bfloat16)));
        wf->expert_gateup_a8(cache.gate(), cache.up(), ff, dgx.p, overflow_r, {y_g.p}, {y_u.p}, true, nullptr);
        Device<int> one_slot(1);
        const std::vector<int> one_slot_v{slots[0]};
        one_slot.put(one_slot_v);
        const A8ExpertRoutes ref_r{one_slot.p, nullptr, nullptr, 1, 1};
        wf->expert_gateup_a8(cache.gate(), cache.up(), ff, dgx.p, ref_r, {ref_g.p}, {ref_u.p}, true, nullptr);
        check_cuda(cudaDeviceSynchronize());
        const auto got_g = y_g.get(size_t(total_a) * ff), got_u = y_u.get(size_t(total_a) * ff);
        const auto exp_g = ref_g.get(ff), exp_u = ref_u.get(ff);
        for (int i = 0; i < ff; ++i) {
            check(bf16_bits(got_g[i]) == bf16_bits(exp_g[i]) && bf16_bits(got_u[i]) == bf16_bits(exp_u[i]),
                  "clamped grouped assignment 0 differs from flat reference");
        }
        for (int i = ff; i < total_a * ff; ++i) {
            check(bf16_bits(got_g[i]) == 0x5a5au && bf16_bits(got_u[i]) == 0x5a5au,
                  "clamped grouped prefill wrote past list_stride");
        }
    }

    // 9. Monotonic extra_bytes across decode_splits transition, fused extra_bytes ignoring counts, and 16B alignment guards.
    {
        Device<int> dummy_s(1), dummy_c(1);
        size_t prev_gu = 0, prev_dn = 0, prev_fused = 0;
        for (int tok = 1; tok <= 12; ++tok) {
            const A8ExpertRoutes r_flat{dummy_s.p, nullptr, nullptr, tok, 8};
            const A8ExpertRoutes r_both{dummy_s.p, dummy_c.p, dummy_c.p, tok, 8, 8, 1};
            const size_t cur_gu = wf->expert_a8_extra_bytes(512, 2048, r_flat, true);
            const size_t cur_dn = wf->expert_a8_extra_bytes(2048, 512, r_flat, false);
            const size_t cur_fused = wf->expert_moe_a8_fused_extra_bytes(512, 2048, r_flat);
            check(cur_gu >= prev_gu && cur_dn >= prev_dn && cur_fused >= prev_fused,
                  "expert_a8_extra_bytes must be monotonic in tokens");
            check(wf->expert_moe_a8_fused_extra_bytes(512, 2048, r_both) == cur_fused,
                  "expert_moe_a8_fused_extra_bytes must ignore routes.counts");
            prev_gu = cur_gu; prev_dn = cur_dn; prev_fused = cur_fused;
        }
        Device<float> dx1(hidden);
        Device<__nv_bfloat16> out1(hidden), eg1(ff), eu1(ff);
        Device<int> s1(1);
        const std::vector<int> s1_v{slots[0]};
        s1.put(s1_v);
        Device<char> ws_big(wf->expert_a8_act_bytes(hidden, 1, true) + 64);
        Device<char> ex_big(wf->expert_moe_a8_fused_extra_bytes(ff, hidden, {s1.p, nullptr, nullptr, 1, 1}) + 64);
        const A8ExpertRoutes r1{s1.p, nullptr, nullptr, 1, 1};
        bool refused_proj_align = false, refused_fused_align = false, refused_fused_counts = false;
        try {
            wf->expert_gateup_a8(cache.gate(), cache.up(), ff, dx1.p, r1, {eg1.p}, {eu1.p}, true, nullptr, ws_big.p, {}, ex_big.p + 4);
        } catch (const std::invalid_argument &) { refused_proj_align = true; }
        try {
            wf->expert_moe_a8_fused(cache.gate(), cache.up(), cache.down(), ff, hidden, dx1.p, r1, out1.p, nullptr, ws_big.p, ws_big.p, {}, ex_big.p + 8);
        } catch (const std::invalid_argument &) { refused_fused_align = true; }
        try {
            const A8ExpertRoutes r_grp{s1.p, dummy_c.p, dummy_c.p, 1, 1, 1, 1};
            wf->expert_moe_a8_fused(cache.gate(), cache.up(), cache.down(), ff, hidden, dx1.p, r_grp, out1.p, nullptr, ws_big.p, ws_big.p, {}, ex_big.p);
        } catch (const std::invalid_argument &) { refused_fused_counts = true; }
        check(refused_proj_align && refused_fused_align && refused_fused_counts,
              "FITQ experts must refuse misaligned extra_workspace/extra_ws and grouped fused routes");
    }

    // 10. Malformed open_packed header must be refused cleanly.
    {
        const fitq_test::TempFolder bad_dir;
        const auto p = (bad_dir.path / "truncated.pack").string();
        { std::ofstream out(p, std::ios::binary); out << "BAD!"; }
        bool threw = false;
        try {
            const auto pk = open_packed(p);
            munmap(const_cast<char *>(pk.map), pk.bytes);
        } catch (const std::exception &) { threw = true; }
        check(threw, "open_packed did not refuse malformed header");
    }

    // 11. Expert rot_in = 8192 (rot_in_log2 = 13): validate, shared act_a8, and GPU expert_gateup_a8 (check_slot +
    // fitq_expert_act_k + rotation_gain(13)) match bit-for-bit; rot_in_log2 = 14 is refused.
    {
        constexpr int wide_rows = 128, wide_cols = 8192;
        auto slot_g = expert_payload(4, 4, wide_rows, wide_cols, 19);
        auto slot_u = expert_payload(4, 4, wide_rows, wide_cols, 21);
        auto slot_d = expert_payload(4, 4, wide_cols, wide_rows, 23);
        FitqMat hdr{};
        for (auto * s : {&slot_g, &slot_u}) {
            std::memcpy(&hdr, s->data(), sizeof hdr);
            hdr.rot_in_log2 = 13;  // 1 << 13 == wide_cols
            std::memcpy(s->data(), &hdr, sizeof hdr);
        }
        // Share gate input signs with up so shared and per-slot activations must match bit-for-bit.
        std::memcpy(slot_u.data() + sizeof hdr, slot_g.data() + sizeof hdr, hdr.sign_bytes);
        wf->validate_expert_slot(slot_g.data(), slot_g.size(), wide_rows, wide_cols);

        auto src8k = [&](int, int) {
            return std::array<ExpertPayload, 3>{
                ExpertPayload{GGML_FITQ_EXPS, {slot_g.data(), slot_g.size()}},
                ExpertPayload{GGML_FITQ_EXPS, {slot_u.data(), slot_u.size()}},
                ExpertPayload{GGML_FITQ_EXPS, {slot_d.data(), slot_d.size()}},
            };
        };
        MixedExpertCache cache8k(1, 1, wide_cols, wide_rows, 1, 16u << 20, src8k, nullptr);
        const auto s8k = cache8k.prepare(0, {0});
        Device<int> dslot8k(1);
        dslot8k.put(s8k);
        const A8ExpertRoutes r8k{dslot8k.p, nullptr, nullptr, 1, 1};
        const auto x8k = inputs(wide_cols);
        Device<float> dx8k(wide_cols), eg_slot(wide_rows), eu_slot(wide_rows), eg_sh(wide_rows), eu_sh(wide_rows);
        dx8k.put(x8k);

        // Unshared path exercises fitq_expert_act_k, check_slot (rot_in_log2 = 13), and rotation_gain(13).
        wf->expert_gateup_a8(cache8k.gate(), cache8k.up(), wide_rows, dx8k.p, r8k,
                             {eg_slot.p}, {eu_slot.p}, false, nullptr);

        // Shared path exercises load_a8_input, act_a8 (hadamard_scale(8192)), and check_slot inside dot/epilogue.
        Device<char> dev_desc(slot_g.size());
        Upload up_desc = [&](const void * src, size_t n) -> const void * {
            dev_desc.put({static_cast<const char *>(src), n});
            return dev_desc.p;
        };
        const Mat in_mat = wf->load_a8_input(slot_g, wide_cols, up_desc, nullptr);
        Device<char> act_buf(wf->a8_act_bytes(wide_cols, 1));
        const A8Act act = wf->a8_act_view(act_buf.p, wide_cols, 1);
        wf->act_a8(in_mat, dx8k.p, 1, wide_cols, act, nullptr);
        wf->expert_gateup_a8(cache8k.gate(), cache8k.up(), wide_rows, dx8k.p, r8k,
                             {eg_sh.p}, {eu_sh.p}, false, nullptr, nullptr, act);
        check_cuda(cudaDeviceSynchronize());

        const auto g0 = eg_slot.get(wide_rows), g1 = eg_sh.get(wide_rows);
        const auto u0 = eu_slot.get(wide_rows), u1 = eu_sh.get(wide_rows);
        check(std::memcmp(g0.data(), g1.data(), g0.size() * sizeof(float)) == 0 &&
              std::memcmp(u0.data(), u1.data(), u0.size() * sizeof(float)) == 0,
              "expert_gateup_a8 at rot_in=8192: per-slot and shared activations differ");

        hdr.rot_in_log2 = 14;
        std::memcpy(slot_g.data(), &hdr, sizeof hdr);
        fitq_test::refuses("rot_in_log2", [&] {
            wf->validate_expert_slot(slot_g.data(), slot_g.size(), wide_rows, wide_cols);
        });
        fitq_test::refuses("rot_in_log2", [&] {
            (void) wf->load_a8_input(slot_g, wide_cols, up_desc, nullptr);
        });
    }

    std::puts("fitq-expert-bank: review regressions (partial wave, identity refusal, load_a8_input, single prepacked lookup, mixed pack stride, rule-14 guidance, ff=4096, count clamp, malformed pack, rot_in=8192) passed");
}
} // namespace

int main() try {
    if (!tqllm::device_caps().mma_m16n8 && !tqllm::device_caps().dp4a) skip_test_without_mma("FITQ mixed expert banks");
    check_bank();
    check_edge_shapes();
    check_review_regressions();
    if (const char * dir = std::getenv("FITQ_MODEL_DIR"); dir && *dir)
        check_real_bank(dir, std::getenv("FITQ_GOLDEN_DIR"));
    else std::puts("FITQ_MODEL_DIR unset or empty: real FITQ expert bank checks skipped");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "fitq-expert-bank: %s\n", e.what());
    return 1;
}
