#include "weight_format.hpp"
#include "device_caps.hpp"
#include "gguf.hpp"
#include "gsq_q2.cuh"
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

using namespace tqllm;
static void check(cudaError_t x) { if (x != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x)); }
static void require(bool ok, const char * msg) { if (!ok) throw std::runtime_error(msg); }
template<class T> struct Device {
    T * p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T> & x) { check(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) { std::vector<T> x(n); check(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return x; }
};
static void run(int cols, int n, bool per_expert, int rows=19) {
    const int experts = 4, topk = 3;
    std::mt19937 rng(cols + n);
    const size_t weights = size_t(experts) * rows * cols;
    std::vector<char> raw(weights / 64 * 18);
    std::vector<float> decoded(weights);
    const float scales[] = {0.f, .5f, -1.f, .0625f};
    for (size_t b = 0; b < weights / 64; ++b) {
        const float d = scales[b % 4]; const auto half = __float2half_rn(d);
        std::memcpy(raw.data() + b * 18, &half, 2);
        for (int j = 0; j < 16; ++j) {
            const unsigned byte = rng() & 255;
            raw[b * 18 + 2 + j] = char(byte);
            for (int t = 0; t < 4; ++t) decoded[b * 64 + j * 4 + t] = d * (int((byte >> (2 * t)) & 3) - 1);
        }
    }
    Device<char> dw(raw.size()); dw.put(raw);
    const auto * format = weight_format(GGML_GSQ_Q2_0);
    require(format && format->has_expert_matvec() && !weight_format(42), "GSQ format not isolated from type42");
    Mat m{dw.p, GGML_GSQ_Q2_0, rows * experts, cols, nullptr, format};
    Device<__half> dense(weights); format->dequant_h(m, dense.p, nullptr);
    auto actual = dense.get(weights);
    for (size_t j = 0; j < weights; ++j) require(__half2float(actual[j]) == decoded[j], "Q2 decode differs from code/scale oracle");
    std::vector<int> ids(n * topk);
    for (int j = 0; j < n * topk; ++j) ids[j] = (j * 3 + 1) % experts;
    Device<int> di(ids.size()); di.put(ids);
    std::vector<__half> x(size_t(cols) * (per_expert ? n * topk : n));
    for (size_t j = 0; j < x.size(); ++j) x[j] = __float2half_rn(.07f * std::sin(float(j * 7)));
    Device<__half> dx(x.size()); dx.put(x);
    Device<__nv_bfloat16> dy(size_t(rows) * ids.size());
    format->expert_matvec(m, dx.p, dy.p, rows, di.p, n, topk, per_expert, nullptr);
    auto y = dy.get(size_t(rows) * ids.size());
    for (size_t a = 0; a < ids.size(); ++a) for (int r = 0; r < rows; ++r) {
        double expect = 0;
        for (int j = 0; j < cols; ++j)
            expect += double(decoded[(size_t(ids[a]) * rows + r) * cols + j]) * __half2float(x[(per_expert ? a : a / topk) * cols + j]);
        const float got = __bfloat162float(y[a * rows + r]);
        require(std::abs(got - expect) <= .005 * std::abs(expect) + 2e-5, "Q2 grouped dot differs from independent double oracle");
    }
    std::vector<__nv_bfloat16> full_grouped;
    {   // grouped experts (prefill): tensor-core kernel
        const int capacity = n * topk;
        std::vector<int> counts(experts, 0), groups(size_t(experts) * capacity, 0);
        for (int a = 0; a < n * topk; ++a) groups[size_t(ids[a]) * capacity + counts[ids[a]]++] = a;
        Device<int> dc(counts.size()), dg(groups.size()); dc.put(counts); dg.put(groups);
        Device<__nv_bfloat16> dyg(size_t(rows) * ids.size());
        check(cudaMemset(dyg.p, 0, size_t(rows) * ids.size() * sizeof(__nv_bfloat16)));
        require(format->expert_gemm(m, dx.p, dyg.p, rows, dc.p, dg.p, capacity, experts, topk, per_expert, nullptr), "Q2 expert_gemm unsupported");
        check(cudaDeviceSynchronize());
        auto yg = dyg.get(size_t(rows) * ids.size()); full_grouped = yg;
        const int tight=*std::max_element(counts.begin(),counts.end());
        if(tight<=8) {
            std::vector<__nv_bfloat16> comparison;
            float elapsed[2]={};
            int arm=0;
            for(int cap:{tight,9}) {
                std::vector<int> packed(size_t(experts)*cap,0);
                for(int e=0;e<experts;++e)for(int j=0;j<counts[e];++j)packed[size_t(e)*cap+j]=groups[size_t(e)*capacity+j];
                Device<int> dp(packed.size());dp.put(packed);
                format->expert_gemm(m,dx.p,dyg.p,rows,dc.p,dp.p,cap,experts,topk,per_expert,nullptr);
                auto got=dyg.get(size_t(rows)*ids.size());
                if(comparison.empty())comparison=got;
                else require(std::memcmp(comparison.data(),got.data(),got.size()*sizeof(got[0]))==0,"Q2 narrow vs wide tile not bit exact");
                require(std::memcmp(full_grouped.data(),got.data(),got.size()*sizeof(got[0]))==0,"Q2 compact groups changed output bits");
                if(rows!=19) {
                    cudaEvent_t begin,end;check(cudaEventCreate(&begin));check(cudaEventCreate(&end));check(cudaEventRecord(begin));
                    for(int rep=0;rep<40;++rep)format->expert_gemm(m,dx.p,dyg.p,rows,dc.p,dp.p,cap,experts,topk,per_expert,nullptr);
                    check(cudaEventRecord(end));check(cudaEventSynchronize(end));check(cudaEventElapsedTime(&elapsed[arm],begin,end));
                    cudaEventDestroy(begin);cudaEventDestroy(end);
                }
                ++arm;
            }
            if(rows!=19)std::printf("Q2_TILE rows=%d k=%d n=%d per=%d narrow_us=%.3f wide_us=%.3f exact=1\n",rows,cols,n,int(per_expert),elapsed[0]*25,elapsed[1]*25);
        }
        for (size_t a = 0; a < ids.size(); ++a) for (int r = 0; r < rows; ++r) {
            double expect = 0;
            for (int j = 0; j < cols; ++j)
                expect += double(decoded[(size_t(ids[a]) * rows + r) * cols + j]) * __half2float(x[(per_expert ? a : a / topk) * cols + j]);
            require(std::abs(__bfloat162float(yg[a * rows + r]) - expect) <= .005 * std::abs(expect) + 2e-5, "Q2 grouped GEMM differs from independent double oracle");
        }
    }
    { // Hot/cold banks must write disjoint assignment rows, retaining rows written by the other bank.
        const int capacity = int(ids.size());
        Device<__nv_bfloat16> merged(size_t(rows) * ids.size());
        const auto sentinel = __float2bfloat16(-123.f);
        merged.put(std::vector<__nv_bfloat16>(size_t(rows) * ids.size(), sentinel));
        for (int parity = 0; parity < 2; ++parity) {
            std::vector<int> counts(experts, 0), groups(size_t(experts) * capacity, 0);
            for (int a = parity; a < n * topk; a += 2) groups[size_t(ids[a]) * capacity + counts[ids[a]]++] = a;
            Device<int> dc(counts.size()), dg(groups.size()); dc.put(counts); dg.put(groups);
            require(format->expert_gemm(m, dx.p, merged.p, rows, dc.p, dg.p, capacity, experts, topk, per_expert, nullptr),
                    "Q2 subset grouped dispatch unavailable");
            check(cudaDeviceSynchronize());
            const auto got = merged.get(size_t(rows) * ids.size());
            for (size_t a = 0; a < ids.size(); ++a) for (int r = 0; r < rows; ++r) {
                const auto v = got[a * rows + r];
                if (!parity && (a & 1)) require(std::memcmp(&v, &sentinel, sizeof(v)) == 0, "Q2 overwrote another bank's row");
                else require(std::memcmp(&v, &full_grouped[a * rows + r], sizeof(v)) == 0, "Q2 subset merge differs from full assignment dispatch");
            }
        }
    }
    { // decode split path (Flash-Next host maps, hot / cold banks): two expert_matvec launches into one output, each with
      // the other's assignments at id -1. A -1 writes nothing, so together they give the full launch's bits.
        const auto sentinel = __float2bfloat16(-123.f);
        for (int parity = 0; parity < 2; ++parity) {
            std::vector<int> part0(ids), part1(ids);
            for (size_t a = 0; a < ids.size(); ++a) ((a + parity) % 2 ? part0 : part1)[a] = -1;
            Device<int> d0(ids.size()), d1(ids.size()); d0.put(part0); d1.put(part1);
            Device<__nv_bfloat16> merged(y.size()); merged.put(std::vector<__nv_bfloat16>(y.size(), sentinel));
            format->expert_matvec(m, dx.p, merged.p, rows, d0.p, n, topk, per_expert, nullptr);
            const auto half = merged.get(y.size());
            for (size_t a = 0; a < ids.size(); ++a) if (part0[a] < 0) for (int r = 0; r < rows; ++r)
                require(std::memcmp(&half[a * rows + r], &sentinel, sizeof(sentinel)) == 0, "Q2 expert_matvec wrote an assignment with id -1");
            format->expert_matvec(m, dx.p, merged.p, rows, d1.p, n, topk, per_expert, nullptr);
            require(std::memcmp(merged.get(y.size()).data(), y.data(), y.size() * sizeof(y[0])) == 0, "Q2 split launches (ids -1) differ from one launch");
        }
    }
    Device<float> logits(size_t(m.rows) * n);
    format->matvec_f32(m, dx.p, logits.p, n, nullptr);
    auto f = logits.get(size_t(m.rows) * n);
    for (int a = 0; a < n; ++a) for (int r = 0; r < m.rows; ++r) {
        double expect = 0;
        for (int j = 0; j < cols; ++j) expect += double(decoded[size_t(r) * cols + j]) * __half2float(x[size_t(a) * cols + j]);
        require(std::abs(f[size_t(a) * m.rows + r] - expect) <= 2e-6 * std::abs(expect) + 2e-6, "Q2 F32 dot differs from oracle");
    }
    cudaGraph_t graph{}; cudaGraphExec_t exec{}; cudaStream_t stream{};
    stream = cudaStreamPerThread; check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    format->expert_matvec(m, dx.p, dy.p, rows, di.p, n, topk, per_expert, stream);
    check(cudaStreamEndCapture(stream, &graph)); check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(cudaGraphLaunch(exec, stream)); check(cudaStreamSynchronize(stream));
    const auto replay = dy.get(y.size()); require(std::memcmp(y.data(), replay.data(), y.size() * sizeof(y[0])) == 0, "Q2 graph replay differs");
    for (auto & id : ids) id = (id + 1) % experts;
    di.put(ids);
    format->expert_matvec(m, dx.p, dy.p, rows, di.p, n, topk, per_expert, stream);
    check(cudaStreamSynchronize(stream)); const auto changed = dy.get(y.size());
    check(cudaGraphLaunch(exec, stream)); check(cudaStreamSynchronize(stream));
    const auto changed_replay = dy.get(y.size());
    require(std::memcmp(changed.data(), changed_replay.data(), changed.size() * sizeof(y[0])) == 0, "Q2 graph ignored changed device IDs");
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
    ids[0] = experts; di.put(ids);
    format->expert_matvec(m, dx.p, dy.p, rows, di.p, n, topk, per_expert, nullptr);
    y = dy.get(y.size()); require(std::isnan(__bfloat162float(y[0])), "invalid device expert ID did not fail closed");
    bool rejected = false;
    try { tqllm_cuda::gsq_q2_matvec_f32(dw.p, dx.p, logits.p, rows, cols, 65536, nullptr); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "Q2 grid overflow accepted");
}
int main() {
    tqllm::skip_test_without_mma("gsq_q2");
    try {
        for (int k : {64, 640, 2560}) for (int n : {1, 2, 4, 6, 8, 12, 200}) for (bool per : {false, true}) run(k, n, per);
        for(int n:{1,2,4,6}) {run(2560,n,false,640);run(640,n,true,2560);}
        for (int n : {1, 2, 8}) { run(6144, n, false, 96); run(3072, n, true, 64); }  // wide rows (MiniMax): dot_wide
        std::puts("GSQ Q2_0: 42 generic +8 real-shape code/scale/oracle/grouped/F32/graph/bounds scenarios PASS"); return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
