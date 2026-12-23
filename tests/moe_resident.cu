// Adaptive residency of host experts (qwen35_rules.hpp res_*, moe_extend/split_ids remap, moe_cpu_post MoeResLink): one
// qwen35moe decode layer as ffn_block runs it (VRAM experts + host experts; host experts resident in a VRAM pool are
// computed from their slots, the rest by the CPU threads), with real Q4_K / Q5_K expert rows:
//  - every assignment is written exactly once, by the side the table names: a resident host expert's rows equal the GPU
//    kernels reading that expert in place from host memory, bit for bit; a non-resident one's equal the CPU threads' rows;
//    the CPU and GPU arithmetic differ (so a row written by both sides, or by the wrong one, is caught);
//  - the same expert from another slot gives the same rows (swapped slots are bit-identical);
//  - one captured graph follows the table between replays (the kernels read it when they run), and a copy in flight into
//    an unmapped slot does not touch the rows;
//  - the committed-column counts (moe_res_count over the posted log) count exactly the columns asked;
//  - negative control: the post without the table (the code before residency) makes the CPU write resident rows: caught.
#include "../src/experts/moe_cpu_pool.hpp"
#include "../src/experts/moe_kernels.cuh"
#include "../src/formats/weight/weight_format.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e_)); } while (0)

static std::vector<uint8_t> rows(uint32_t type, int nrows, int cols, std::mt19937 & rng) {  // as tests/moe_cpu_pool.cu
    const int64_t rb = tqllm::cpu::kq_row_bytes(type, cols);
    std::vector<uint8_t> w(size_t(rb * nrows));
    for (auto & b : w) b = uint8_t(rng());
    const int bb = int(rb / (cols / 256));
    for (int64_t k = 0; k < int64_t(w.size()) / bb; ++k) {
        uint8_t * p = w.data() + k * bb;
        const uint16_t d = uint16_t(0x1400 + rng() % 0x0400), m = uint16_t(0x1000 + rng() % 0x0400);
        const int off = type == 14 ? 208 : 0;
        std::memcpy(p + off, &d, 2);
        if (type != 14) std::memcpy(p + off + 2, &m, 2);
    }
    return w;
}

int main() {
    const int H = 512, F = 512, E = 16, K = 4, N = 5, S = 6;  // S pool slots
    std::mt19937 rng(7);
    // experts 0-3 VRAM (static core), 4-15 host (all CPU-computable); cold index c = e - 4
    std::vector<char> cold(E, 2);
    for (int e = 0; e < 4; ++e) cold[size_t(e)] = 0;
    const int NC = 12;
    std::vector<int> hot_slot(E, -1), cold_slot(E, -1), cpu_slot(E, -1);
    for (int e = 0; e < E; ++e) (e < 4 ? hot_slot[size_t(e)] : cold_slot[size_t(e)]) = e < 4 ? e : e - 4;
    for (int e = 4; e < E; ++e) cpu_slot[size_t(e)] = e - 4;
    const auto g_all = rows(12, E * F, H, rng), u_all = rows(12, E * F, H, rng), d_all = rows(13, E * H, F, rng);
    auto part = [&](const std::vector<uint8_t> & all, int e0, int e1) {
        const size_t eb = all.size() / E;
        return std::vector<char>(all.begin() + long(eb * size_t(e0)), all.begin() + long(eb * size_t(e1)));
    };
    std::vector<void *> host_blocks, dev_blocks;
    const tqllm::Upload to_host = [&](const void * h, size_t b) -> const void * {
        void * p = nullptr, * d = nullptr;
        CK(cudaHostAlloc(&p, b, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memcpy(p, h, b);
        host_blocks.push_back(p);
        CK(cudaHostGetDevicePointer(&d, p, 0));
        return d;
    };
    const tqllm::Upload to_dev = [&](const void * h, size_t b) -> const void * {
        void * d = nullptr;
        CK(cudaMalloc(&d, b));
        CK(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice));
        dev_blocks.push_back(d);
        return d;
    };
    auto load = [](uint32_t type, const std::vector<char> & raw, int r, int c, const tqllm::Upload & up) {
        return tqllm::weight_format(type)->load(raw, r, c, up, nullptr);
    };
    const tqllm::Mat hg = load(12, part(g_all, 0, 4), 4 * F, H, to_dev), hu = load(12, part(u_all, 0, 4), 4 * F, H, to_dev),
                     hd = load(13, part(d_all, 0, 4), 4 * H, F, to_dev);
    const tqllm::Mat cg = load(12, part(g_all, 4, E), NC * F, H, to_host), cu = load(12, part(u_all, 4, E), NC * F, H, to_host),
                     cd = load(13, part(d_all, 4, E), NC * H, F, to_host);
    CK(cudaDeviceSynchronize());
    // the pool: per span (gate, aux, up, aux, down, aux) S slots of one expert's bytes
    const tqllm::Mat * m3[3] = {&cg, &cu, &cd};
    long long sb[6] = {};
    char * pool[6] = {};
    for (int j = 0; j < 3; ++j) {
        const tqllm::Mat & m = *m3[j];
        const long long per = m.rows / NC;
        sb[2 * j] = per * (long long)m.fmt->row_bytes(m.cols);
        sb[2 * j + 1] = m.aux ? per * (long long)m.fmt->aux_row_bytes(m.cols) : 0;
        for (int a = 0; a < 2; ++a)
            if (sb[2 * j + a]) CK(cudaMalloc(&pool[2 * j + a], size_t(sb[2 * j + a]) * S));
    }
    tqllm::Mat pg = cg, pu = cu, pd = cd;
    tqllm::Mat * pm[3] = {&pg, &pu, &pd};
    for (int j = 0; j < 3; ++j) {
        pm[j]->p = pool[2 * j];
        if (pm[j]->aux) pm[j]->aux = pool[2 * j + 1];
        pm[j]->rows = int(m3[j]->rows / NC) * S;
    }
    auto copy_in = [&](int c, int slot, cudaStream_t st) {  // the engine's res_copy_spans: expert c of the host set -> slot
        for (int j = 0; j < 3; ++j) {
            const tqllm::Mat & m = *m3[j];
            CK(cudaMemcpyAsync(pool[2 * j] + size_t(slot) * size_t(sb[2 * j]), static_cast<const char *>(m.p) + c * sb[2 * j],
                               size_t(sb[2 * j]), cudaMemcpyDefault, st));
            if (sb[2 * j + 1])
                CK(cudaMemcpyAsync(pool[2 * j + 1] + size_t(slot) * size_t(sb[2 * j + 1]), static_cast<const char *>(m.aux) + c * sb[2 * j + 1],
                                   size_t(sb[2 * j + 1]), cudaMemcpyDefault, st));
        }
    };
    // CPU pool over the host set in place
    tqllm::MoeCpuPool cpu(H, F, 1);
    if (cpu.bind_host_layer(0, cg, cu, cd, cold) != NC) { std::fprintf(stderr, "FAIL bind\n"); return 1; }
    cpu.start(3);
    int * dev_i = nullptr;
    CK(cudaMalloc(&dev_i, (3 + tqllm::MoeCpuReq::kMaxAssign) * 4));
    CK(cudaMemset(dev_i, 0, (3 + tqllm::MoeCpuReq::kMaxAssign) * 4));
    const tqllm_cuda::MoeCpuLink link{cpu.req_dev(), static_cast<__half *>(cpu.x_dev()), static_cast<const __nv_bfloat16 *>(cpu.out_dev()),
                                      reinterpret_cast<const unsigned *>(cpu.done_dev()), reinterpret_cast<unsigned *>(dev_i),
                                      reinterpret_cast<unsigned *>(dev_i + 1), dev_i + 3, dev_i + 2};
    // inputs: N tokens, K routed each; every host expert routed at least once, expert 6 by three tokens
    std::vector<int> ids(size_t(N) * K);
    for (int t = 0; t < N; ++t) {
        std::vector<int> pick(E);
        for (int i = 0; i < E; ++i) pick[size_t(i)] = i;
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int k = 0; k < K; ++k) ids[size_t(t * K + k)] = pick[size_t(k)];
    }
    for (int e = 4, a = 0; e < E; ++e, a += 2) if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids[size_t(a % (N * K))] = e;
    for (int t = 0; t < 3; ++t)
        if (std::find(ids.begin() + t * K, ids.begin() + (t + 1) * K, 6) == ids.begin() + (t + 1) * K) ids[size_t(t * K + 3)] = 6;
    std::vector<__half> x(size_t(N) * H);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : x) v = __float2half(nd(rng));
    int *d_ids, *d_hot, *d_cold, *d_cpu, *d_hid, *d_cid, *d_tab, *d_log;
    unsigned long long * d_cnt;
    __half *d_x, *d_act;
    __nv_bfloat16 *d_g, *d_u, *d_out;
    CK(cudaMalloc(&d_ids, ids.size() * 4)); CK(cudaMalloc(&d_hot, E * 4)); CK(cudaMalloc(&d_cold, E * 4)); CK(cudaMalloc(&d_cpu, E * 4));
    CK(cudaMalloc(&d_hid, N * K * 4)); CK(cudaMalloc(&d_cid, N * K * 4)); CK(cudaMalloc(&d_tab, NC * 4));
    CK(cudaMalloc(&d_log, tqllm::MoeCpuReq::kMaxTokens * K * 4)); CK(cudaMalloc(&d_cnt, E * 8));
    CK(cudaMalloc(&d_x, x.size() * 2)); CK(cudaMalloc(&d_act, size_t(N) * K * F * 2));
    CK(cudaMalloc(&d_g, size_t(N) * K * F * 2)); CK(cudaMalloc(&d_u, size_t(N) * K * F * 2)); CK(cudaMalloc(&d_out, size_t(N) * K * H * 2));
    CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hot, hot_slot.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cold, cold_slot.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cpu, cpu_slot.data(), E * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_log, 0xff, tqllm::MoeCpuReq::kMaxTokens * K * 4));
    CK(cudaStreamSynchronize(cudaStreamPerThread));  // the uploads are on this stream, the layers on `s` and `side`
    cudaStream_t s, side;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    // the layer as ffn_block's decode path runs it (no fused shared expert); in_place: the reference that reads every host
    // expert from host memory with the GPU kernels (no CPU side); old_post: the post without the table
    auto layer = [&](cudaStream_t st, bool in_place, bool old_post) {
        const int * remap = in_place ? nullptr : d_tab;
        tqllm_cuda::moe_split_ids(d_ids, d_hot, d_cold, d_hid, d_cid, N * K, st, remap);
        if (!in_place) {
            tqllm_cuda::MoeResLink rl;
            if (!old_post) rl = {d_cold, d_tab, d_log, nullptr};
            tqllm_cuda::moe_cpu_post(d_ids, N, K, K, d_cpu, 0, d_x, H, link, st, rl);
        }
        const tqllm::Mat & g = in_place ? cg : pg, & u = in_place ? cu : pu, & d = in_place ? cd : pd;
        g.fmt->expert_matvec2(g, u, d_x, d_g, d_u, F, d_cid, N, K, st);
        hg.fmt->expert_matvec2(hg, hu, d_x, d_g, d_u, F, d_hid, N, K, st);
        tqllm_cuda::moe_swiglu(d_g, d_u, d_act, N * K * F, st);
        d.fmt->expert_matvec(d, d_act, d_out, H, d_cid, N, K, true, st);
        hd.fmt->expert_matvec(hd, d_act, d_out, H, d_hid, N, K, true, st);
        if (!in_place) tqllm_cuda::moe_cpu_wait(link, d_out, H, st);
    };
    const uint16_t sentinel = 0x7FC1;
    const std::vector<uint16_t> fill(size_t(N) * K * H, sentinel);
    auto out_rows = [&](cudaStream_t st) {
        std::vector<uint16_t> o(fill.size());
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(o.data(), d_out, o.size() * 2, cudaMemcpyDeviceToHost));
        return o;
    };
    auto set_table = [&](const std::vector<int> & t, cudaStream_t st) { CK(cudaMemcpyAsync(d_tab, t.data(), NC * 4, cudaMemcpyHostToDevice, st)); };
    // references: GPU arithmetic for every expert (in place), CPU arithmetic for the host experts (empty table)
    CK(cudaMemcpyAsync(d_out, fill.data(), fill.size() * 2, cudaMemcpyHostToDevice, s));
    layer(s, true, false);
    const auto gpu_ref = out_rows(s);
    const std::vector<int> none(NC, -1);
    set_table(none, s);
    CK(cudaMemcpyAsync(d_out, fill.data(), fill.size() * 2, cudaMemcpyHostToDevice, s));
    layer(s, false, false);
    const auto cpu_ref = out_rows(s);
    int fails = 0, differ = 0;
    for (int a = 0; a < N * K; ++a) {
        const int e = ids[size_t(a)];
        const bool same = !std::memcmp(gpu_ref.data() + size_t(a) * H, cpu_ref.data() + size_t(a) * H, size_t(H) * 2);
        if (e < 4 && !same) { std::fprintf(stderr, "FAIL VRAM expert %d: rows depend on the table\n", e); ++fails; }
        if (e >= 4 && !same) ++differ;
        for (int j = 0; j < H; ++j)
            if (cpu_ref[size_t(a) * H + j] == sentinel) { std::fprintf(stderr, "FAIL assignment %d not written\n", a); ++fails; break; }
    }
    if (differ == 0) { std::fprintf(stderr, "FAIL CPU and GPU rows are equal: the side checks below would be vacuous\n"); ++fails; }
    // a table: rows of resident experts must be the GPU's, the others the CPU's, each written once
    auto check = [&](const std::vector<int> & t, const std::vector<uint16_t> & o, const char * what) {
        int bad = 0;
        for (int a = 0; a < N * K; ++a) {
            const int e = ids[size_t(a)];
            const bool gpu = e < 4 || t[size_t(e - 4)] >= 0;
            const auto & want = gpu ? gpu_ref : cpu_ref;
            if (std::memcmp(o.data() + size_t(a) * H, want.data() + size_t(a) * H, size_t(H) * 2)) {
                if (!bad) std::fprintf(stderr, "%s: assignment %d (expert %d) is not the %s side's rows\n", what, a, e, gpu ? "GPU" : "CPU");
                ++bad;
            }
        }
        return bad;
    };
    // T1: experts 4, 6, 9 resident in slots 0, 3, 5; T2: 6 moved to slot 1 (copied there), 9 unmapped, 11 mapped in slot 5
    std::vector<int> t1(none), t2(none);
    t1[0] = 0, t1[2] = 3, t1[5] = 5;
    copy_in(0, 0, s), copy_in(2, 3, s), copy_in(5, 5, s);
    set_table(t1, s);
    CK(cudaMemcpyAsync(d_out, fill.data(), fill.size() * 2, cudaMemcpyHostToDevice, s));
    layer(s, false, false);
    const auto o1 = out_rows(s);
    if (check(t1, o1, "table 1")) ++fails;
    // captured graph: replays follow the table; a copy in flight into an unmapped slot (2) changes nothing
    cudaGraph_t graph;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    layer(s, false, false);
    CK(cudaStreamEndCapture(s, &graph));
    CK(cudaGraphInstantiate(&ge, graph, 0));
    for (int r = 0; r < 20; ++r) {
        const bool second = r % 2;
        if (second) {
            t2 = none;
            t2[0] = 0, t2[2] = 1, t2[7] = 5;
            copy_in(2, 1, s), copy_in(7, 5, s);  // slot 5 held expert 9, unmapped in t2 before the copy (same stream: ordered)
        } else {
            copy_in(5, 5, s), copy_in(2, 3, s);
        }
        const auto & t = second ? t2 : t1;
        set_table(t, s);
        copy_in(10, 2, side);  // in flight beside the replay: slot 2 is mapped in neither table
        CK(cudaMemcpyAsync(d_out, fill.data(), fill.size() * 2, cudaMemcpyHostToDevice, s));
        CK(cudaGraphLaunch(ge, s));
        const auto o = out_rows(s);
        CK(cudaStreamSynchronize(side));
        if (check(t, o, second ? "graph replay, table 2" : "graph replay, table 1")) { ++fails; break; }
    }
    // swapped slots are bit-identical: expert 6 from slot 3 (table 1) and from slot 1 (table 2) gave the GPU reference both
    // times (checked above); state it directly on its rows too
    {
        std::vector<int> ta(none), tb(none);
        ta[2] = 3, tb[2] = 1;
        copy_in(2, 3, s), copy_in(2, 1, s);
        std::vector<uint16_t> oa, ob;
        for (int i = 0; i < 2; ++i) {
            set_table(i ? tb : ta, s);
            CK(cudaMemcpyAsync(d_out, fill.data(), fill.size() * 2, cudaMemcpyHostToDevice, s));
            layer(s, false, false);
            (i ? ob : oa) = out_rows(s);
        }
        for (int a = 0; a < N * K; ++a)
            if (ids[size_t(a)] == 6 && std::memcmp(oa.data() + size_t(a) * H, ob.data() + size_t(a) * H, size_t(H) * 2)) {
                std::fprintf(stderr, "FAIL expert 6 from slot 3 and slot 1 differ\n"); ++fails; break;
            }
    }
    // the posted log and the committed-column counts: columns [1, 4) of the last step
    {
        CK(cudaMemsetAsync(d_cnt, 0, E * 8, s));
        tqllm_cuda::moe_res_count(d_log, tqllm::MoeCpuReq::kMaxTokens * K, 1, 1, 3, K, E, d_cnt, s);
        std::vector<unsigned long long> cnt(E);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(cnt.data(), d_cnt, E * 8, cudaMemcpyDeviceToHost));
        std::vector<unsigned long long> want(E, 0);
        for (int a = K; a < 4 * K; ++a) ++want[size_t(ids[size_t(a)])];
        if (cnt != want) { std::fprintf(stderr, "FAIL committed-column counts differ from the routed ids of columns 1-3\n"); ++fails; }
    }
    // negative control: the post without the table (before residency) lets the CPU overwrite resident rows
    set_table(t1, s);
    copy_in(0, 0, s), copy_in(2, 3, s), copy_in(5, 5, s);
    CK(cudaMemcpyAsync(d_out, fill.data(), fill.size() * 2, cudaMemcpyHostToDevice, s));
    layer(s, false, true);
    const auto old = out_rows(s);
    if (!check(t1, old, "negative control (post without the table)")) {
        std::fprintf(stderr, "FAIL the check does not catch a CPU-written resident row\n"); ++fails;
    } else std::printf("negative control: the post without the table is caught (resident rows written by the CPU)\n");
    for (void * p : host_blocks) cudaFreeHost(p);
    for (void * p : dev_blocks) cudaFree(p);
    if (fails) { std::printf("moe_resident: FAIL\n"); return 1; }
    std::printf("moe_resident: ok (%d of %d assignments differ between CPU and GPU arithmetic)\n", differ, N * K);
    return 0;
}
