#include "device_caps.hpp"
#include "fitq2.hpp"
#include "fitq_codec.hpp"
#include "fitq_mat.hpp"
#include "fitq_v2.hpp"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tqllm;
using namespace tqllm::fitq;

void check(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("FITQ2 decode test failed: " + msg);
}

void ck(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(std::string("FITQ2 decode CUDA error: ") + cudaGetErrorString(err));
}

template<class T>
struct DevBuf {
    T * p = nullptr;
    explicit DevBuf(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T))); }
    ~DevBuf() { cudaFree(p); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void put(std::span<const T> x) {
        if (!x.empty()) ck(cudaMemcpy(p, x.data(), x.size_bytes(), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        std::vector<T> out(n);
        if (n) ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

struct OwnedPool {
    std::vector<void *> ptrs;
    ~OwnedPool() { for (void * p : ptrs) cudaFree(p); }
    Upload uploader() {
        return [this](const void * host, size_t bytes) -> const void * {
            void * d = nullptr;
            ck(cudaMalloc(&d, std::max<size_t>(16, bytes)));
            ptrs.push_back(d);
            if (bytes) ck(cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice));
            return d;
        };
    }
};

std::vector<char> make_v2_payload(uint8_t code, int rows, int cols, bool rot_out, bool expert_slot, uint32_t seed) {
    std::mt19937 rng(seed);
    FitqMat hdr{};
    hdr.code = code;
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(cols);
    hdr.rot_in_log2 = 7;
    hdr.rot_out_log2 = rot_out ? 7 : 0;
    hdr.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (rot_out ? kFitqFlagOutSign : 0u));
    hdr.sign_bytes = uint32_t(cols / 8);
    hdr.row_scale_bytes = uint32_t(rows) * 4u;
    hdr.out_sign_bytes = rot_out ? uint32_t(rows / 8) : 0u;
    hdr.unit = code == 3 ? 0.14546478f : (code == 5 ? 0.03301749f : 0.03549775f);
    hdr.centre = fitq_code_centre(code);
    const size_t tile_b = fitq_tile_bytes(code);
    const size_t tiles = size_t(rows / 16) * size_t(cols / 16);
    hdr.stream_bytes = uint32_t(tiles * tile_b);
    const size_t stream_off = fitq_stream_offset(hdr, false);
    const size_t total = expert_slot ? size_t(fitq2_slot_bytes(hdr)) : (stream_off + hdr.stream_bytes);
    hdr.slot_bytes = expert_slot ? uint32_t(total) : 0u;

    std::vector<char> raw(total, 0);
    std::memcpy(raw.data(), &hdr, sizeof hdr);
    size_t off = sizeof hdr;
    for (size_t i = 0; i < hdr.sign_bytes; ++i) raw[off + i] = char(rng() & 255u);
    off += hdr.sign_bytes;
    std::uniform_real_distribution<float> sdist(0.05f, 0.35f);
    for (int r = 0; r < rows; ++r) {
        const float sc = sdist(rng);
        std::memcpy(raw.data() + off + size_t(r) * 4u, &sc, 4u);
    }
    off += hdr.row_scale_bytes;
    for (size_t i = 0; i < hdr.out_sign_bytes; ++i) raw[off + i] = char(rng() & 255u);
    off += hdr.out_sign_bytes;
    for (size_t i = 0; i < hdr.stream_bytes; ++i) raw[off + i] = char(rng() & 255u);
    return raw;
}

std::vector<float> make_inputs(int cols, int tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> x(size_t(cols) * size_t(tokens));
    for (float & v : x) v = dist(rng);
    return x;
}

void test_decode_pipeline_edges_and_mixed_banks() {
    std::printf("-- test_decode_pipeline_edges_and_mixed_banks --\n");
    OwnedPool pool;
    auto up = pool.uploader();
    uint32_t seed = 7100u;

    // 1. Short-K & uneven-tail dense decode (nb = 1, 2, 3, 5, 17 across splits=1 and splits=2) for fq3p5/fq5/fq6:
    //    exercises b_start >= b1 skip, kCrossB cross-block prefetch (b + 4 < b1), uneven split boundaries,
    //    and n=1 vs n=8 bitwise invariance on the 128-thread fitq2_mma8_k kernel.
    const std::pair<uint32_t, uint8_t> dcodes[] = {
        {GGML_FITQ2_FQ3P5, 3}, {GGML_FITQ2_FQ5, 5}, {GGML_FITQ2_FQ6, kFitqCodeFq6},
    };
    for (auto [gguf, code] : dcodes) {
        const auto * fmt = weight_format(gguf);
        for (int cols : {128, 256, 384, 640, 2176}) {
            if (code != 3 && cols > 384) continue;
            for (bool rot_out : {false, true}) {
                const int rows = 128;
                const auto raw = make_v2_payload(code, rows, cols, rot_out, false, seed++);
                const Mat m = fmt->load(raw, rows, cols, up, nullptr);
                const auto x = make_inputs(cols, 8, seed++);
                DevBuf<float> dx(x.size()), dy8(size_t(8) * rows), dy1(rows);
                dx.put(x);
                fmt->project_a8(m, dx.p, dy8.p, A8OutMode::F32, 8, nullptr);
                ck(cudaDeviceSynchronize());
                const auto y8 = dy8.get(size_t(8) * rows);
                std::vector<float> ref(rows);
                for (int t = 0; t < 8; ++t) {
                    fitq2_a8_block128_matvec(raw, x.data() + size_t(t) * cols, ref.data(), rows, cols);
                    for (int r = 0; r < rows; ++r) {
                        check(std::fabs(y8[size_t(t) * rows + r] - ref[r]) <= 5e-4f,
                              "short-K/uneven dense parity failed");
                    }
                    if (t == 0 || t == 7) {
                        fmt->project_a8(m, dx.p + size_t(t) * cols, dy1.p, A8OutMode::F32, 1, nullptr);
                        ck(cudaDeviceSynchronize());
                        const auto y1 = dy1.get(rows);
                        check(std::memcmp(y1.data(), y8.data() + size_t(t) * rows, size_t(rows) * sizeof(float)) == 0,
                              "short-K/uneven dense n=1 vs n=8 bitwise invariance failed");
                    }
                }
            }
        }
    }

    // 2. Short-K & uneven-tail uniform FQ3P5 routed expert banks (cols=128, 256, 384, 1408) across flat & dedup.
    const auto * efmt = weight_format(GGML_FITQ2_EXPS);
    constexpr int kDS = tqllm_cuda::kDedupStride, kDC = tqllm_cuda::kDedupCols;
    auto make_bank = [&](const std::vector<std::vector<char>> & raws, int rows, int cols) {
        size_t max_sb = 0;
        for (const auto & r : raws) max_sb = std::max(max_sb, r.size());
        std::vector<char> bank_h(raws.size() * max_sb, 0);
        for (size_t e = 0; e < raws.size(); ++e) {
            char * dst = bank_h.data() + e * max_sb;
            std::memcpy(dst, raws[e].data(), raws[e].size());
            FitqMat hdr{};
            std::memcpy(&hdr, dst, sizeof hdr);
            hdr.slot_bytes = uint32_t(max_sb);
            std::memcpy(dst, &hdr, sizeof hdr);
        }
        return Mat{up(bank_h.data(), bank_h.size()), GGML_FITQ2_EXPS, rows * int(raws.size()), cols,
                   nullptr, efmt, nullptr, uint32_t(max_sb)};
    };
    auto make_dmap = [&](const std::vector<int> & slots, int S, int topk) {
        std::vector<int> dmap(size_t(S) * kDS, 0);
        for (int e = 0; e < S; ++e) {
            int * ent = dmap.data() + size_t(e) * kDS;
            ent[0] = e;
            int cnt = 0;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i] == e) { ent[2 + cnt] = int(i) / topk; ent[2 + kDC + cnt] = int(i); ++cnt; }
            }
            ent[1] = cnt;
        }
        return dmap;
    };

    for (int cols : {128, 256, 384, 1408}) {
        const int rows = 128, S = 3, tokens = (cols == 1408 ? 8 : 3), topk = (cols == 1408 ? 1 : 2), a = tokens * topk;
        std::vector<std::vector<char>> raws(S);
        for (int e = 0; e < S; ++e) raws[e] = make_v2_payload(3, rows, cols, e != 1, true, seed++);
        const Mat bank = make_bank(raws, rows, cols);
        // cols==1408 (nb=11, splits=2, uneven [0,5)/[5,11)) also exercises full kDedupCols=8 on slot 0.
        const std::vector<int> slots = (cols == 1408)
            ? std::vector<int>{0, 0, 0, 0, 0, 0, 0, 0}
            : std::vector<int>{0, 1, 1, 2, 2, 0};
        const auto dmap = make_dmap(slots, S, topk);
        const auto x = make_inputs(cols, tokens, seed++);
        DevBuf<int> d_sl(slots.size()), d_dm(dmap.size());
        d_sl.put(slots); d_dm.put(dmap);
        DevBuf<float> dx(x.size()), dy_fl(size_t(a) * rows), dy_dd(size_t(a) * rows);
        dx.put(x);
        A8ExpertRoutes r_fl{d_sl.p, nullptr, nullptr, tokens, topk};
        A8ExpertRoutes r_dd{d_sl.p, nullptr, nullptr, tokens, topk, 0, 0, d_dm.p, S};
        efmt->expert_gateup_a8(bank, {}, rows, dx.p, r_fl, {dy_fl.p}, {}, false, nullptr);
        efmt->expert_gateup_a8(bank, {}, rows, dx.p, r_dd, {dy_dd.p}, {}, false, nullptr);
        ck(cudaDeviceSynchronize());
        const auto fl = dy_fl.get(size_t(a) * rows), dd = dy_dd.get(size_t(a) * rows);
        std::vector<float> ref(rows);
        for (int i = 0; i < a; ++i) {
            fitq2_a8_block128_matvec(raws[slots[i]], x.data() + size_t(i / topk) * cols, ref.data(), rows, cols);
            for (int r = 0; r < rows; ++r) {
                check(std::fabs(fl[size_t(i) * rows + r] - ref[r]) <= 1e-3f, "short-K/uneven FQ3P5 flat parity");
                check(std::fabs(dd[size_t(i) * rows + r] - ref[r]) <= 1e-3f, "short-K/uneven FQ3P5 dedup parity");
            }
        }
    }

    // 3. Mixed-code bank (FQ3P5 + FQ5 + FQ6 padded to FQ6 slot stride) + paired asymmetric gate/up in both orders:
    //    ensures v2_slot_only_fq3p5 cleanly dispatches to generic <0> across flat, dedup splits=1, and uneven splits=2.
    for (int cols : {256, 1408}) {
        const int rows = 128, S = 3, tokens = 3, topk = 2, a = tokens * topk;
        const uint8_t codes[3] = {3, 5, kFitqCodeFq6};
        std::vector<std::vector<char>> raws(S), g3_raws(S);
        for (int e = 0; e < S; ++e) {
            raws[e] = make_v2_payload(codes[e], rows, cols, e != 2, true, seed++);
            g3_raws[e] = make_v2_payload(3, rows, cols, true, true, seed++);
        }
        const Mat mixed_bank = make_bank(raws, rows, cols);
        const Mat g3_bank = make_bank(g3_raws, rows, cols);
        const std::vector<int> slots = {0, 1, 2, 0, 1, 2};
        const auto dmap = make_dmap(slots, S, topk);
        const auto x = make_inputs(cols, tokens, seed++);
        DevBuf<int> d_sl(slots.size()), d_dm(dmap.size());
        d_sl.put(slots); d_dm.put(dmap);
        DevBuf<float> dx(x.size()), dg_fl(size_t(a) * rows), du_fl(size_t(a) * rows), dg_dd(size_t(a) * rows), du_dd(size_t(a) * rows);
        dx.put(x);
        A8ExpertRoutes r_fl{d_sl.p, nullptr, nullptr, tokens, topk};
        A8ExpertRoutes r_dd{d_sl.p, nullptr, nullptr, tokens, topk, 0, 0, d_dm.p, S};
        for (bool rev : {false, true}) {
            const Mat & b0 = rev ? mixed_bank : g3_bank;
            const Mat & b1 = rev ? g3_bank : mixed_bank;
            const auto & r0 = rev ? raws : g3_raws;
            const auto & r1 = rev ? g3_raws : raws;
            efmt->expert_gateup_a8(b0, b1, rows, dx.p, r_fl, {dg_fl.p}, {du_fl.p}, false, nullptr);
            efmt->expert_gateup_a8(b0, b1, rows, dx.p, r_dd, {dg_dd.p}, {du_dd.p}, false, nullptr);
            ck(cudaDeviceSynchronize());
            const auto gf = dg_fl.get(size_t(a) * rows), uf = du_fl.get(size_t(a) * rows);
            const auto gd = dg_dd.get(size_t(a) * rows), ud = du_dd.get(size_t(a) * rows);
            std::vector<float> ref_g(rows), ref_u(rows);
            for (int i = 0; i < a; ++i) {
                const float * xt = x.data() + size_t(i / topk) * cols;
                fitq2_a8_block128_matvec(r0[slots[i]], xt, ref_g.data(), rows, cols);
                fitq2_a8_block128_matvec(r1[slots[i]], xt, ref_u.data(), rows, cols);
                for (int r = 0; r < rows; ++r) {
                    check(std::fabs(gf[size_t(i) * rows + r] - ref_g[r]) <= 1e-3f, "paired asym gate flat parity");
                    check(std::fabs(uf[size_t(i) * rows + r] - ref_u[r]) <= 1e-3f, "paired asym up flat parity");
                    check(std::fabs(gd[size_t(i) * rows + r] - ref_g[r]) <= 1e-3f, "paired asym gate dedup parity");
                    check(std::fabs(ud[size_t(i) * rows + r] - ref_u[r]) <= 1e-3f, "paired asym up dedup parity");
                }
            }
        }
    }
}

} // namespace

int main() {
    if (!tqllm::has_mma_m16n8() && !tqllm::device_caps().dp4a) {
        std::printf("SKIP: FITQ2 decode edges require sm_61+\n");
        return 77;
    }
    test_decode_pipeline_edges_and_mixed_banks();
    std::printf("\nPASS: FITQ 2.0 decode pipeline edges and mixed banks\n");
    return 0;
}
