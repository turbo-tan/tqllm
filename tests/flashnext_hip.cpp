// AMD ROCm/HIP parity and regression tests for FlashNext / Qwen4 + DFlash2 + MoE + attention_gen + Fp8Gemm + Q8E fused ops.
#include "core/attention_gen.cuh"
#include "core/attn_volta.cuh"
#include "core/fp8_gemm.cuh"
#include "core/graph_lifetime_hooks.hpp"
#include "device_caps.hpp"
#include "engine/registry.hpp"
#include "experts/moe_kernels.cuh"
#include "formats/weight/quant_kernels.cuh"
#include "formats/weight/volta_gemv.hpp"
#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"
#include "moe_topk_parity_test.hpp"
#include "spec/dflash_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void ck_blas(cublasStatus_t s, const char * what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL %s: blas status %d\n", what, int(s));
        std::exit(1);
    }
}

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

template <class T>
struct DevBuf {
    T * p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        if (count) ck(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
    }
    ~DevBuf() {
        if (p) (void) cudaFree(p);
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void upload(const std::vector<T> & v) {
        check(v.size() == n, "DevBuf::upload size mismatch");
        if (n) ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    std::vector<T> download() const {
        std::vector<T> out(n);
        if (n) ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return out;
    }
};

inline __nv_bfloat16 f_to_bf16(float f) { return __float2bfloat16_rn(f); }
inline float bf16_val(__nv_bfloat16 x) { return __bfloat162float(x); }

float silu(float x) { return x / (1.0f + std::exp(-x)); }

void accum_err(float & err, float got, float ref, const char * msg) {
    if (!std::isfinite(got) || !std::isfinite(ref)) {
        std::fprintf(stderr, "FAIL %s: non-finite value (got=%g, ref=%g)\n", msg, got, ref);
        std::exit(1);
    }
    err = std::max(err, std::fabs(got - ref));
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    check(a.size() == b.size(), "max_abs_diff size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

std::vector<float> rand_vec(size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float & x : v) x = dist(rng);
    return v;
}

// 1. Engine registration
void test_engine_registration() {
    const auto * fn = tqllm::find_engine("/tmp/dummy_model.tqfn");
    check(fn != nullptr && fn->name == "flashnext", "find_engine(.tqfn) must select flashnext");
    const auto * unp = tqllm::find_engine("/tmp");
    check(unp != nullptr && unp->name == "unported-hip", "non-model directory must fall back to unported-hip");
    std::printf("ok: engine_registration\n");
}

// 2. Runtime cudaGraphExecUpdate 3-arg wrapper & CUBLAS_COMPUTE_16F
void test_shims() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream create");
    DevBuf<float> a(64), b(64);
    a.upload(rand_vec(64, 101));

    cudaGraph_t g1 = nullptr, g2 = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture 1");
    ck(cudaMemcpyAsync(b.p, a.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, s), "memcpy 1");
    ck(cudaStreamEndCapture(s, &g1), "end capture 1");
    ck(cudaGraphInstantiate(&exec, g1, 0), "instantiate");

    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture 2");
    ck(cudaMemcpyAsync(b.p, a.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, s), "memcpy 2");
    ck(cudaStreamEndCapture(s, &g2), "end capture 2");

    cudaGraphExecUpdateResultInfo info{};
    const cudaError_t upd = cudaGraphExecUpdate(exec, g2, &info);
    check(upd == cudaSuccess && info.result == cudaGraphExecUpdateSuccess, "cudaGraphExecUpdate must succeed");
    ck(cudaGraphLaunch(exec, s), "graph launch");
    ck(cudaStreamSynchronize(s), "graph sync");
    check(max_abs_diff(a.download(), b.download()) == 0.0f, "graph memcpy parity");

    (void) cudaGraphExecDestroy(exec);
    (void) cudaGraphDestroy(g2);
    (void) cudaGraphDestroy(g1);

    // Cross-thread cudaGraphExecUpdate after creator thread exits must force re-instantiation on the new thread.
    {
        DevBuf<float> src1(64), src2(64), dst(64);
        const auto v1 = rand_vec(64, 111);
        const auto v2 = rand_vec(64, 112);
        src1.upload(v1);
        src2.upload(v2);
        cudaGraphExec_t cross_exec = nullptr;
        std::thread t1([&] {
            cudaGraph_t cg = nullptr;
            ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "t1 begin");
            ck(cudaMemcpyAsync(dst.p, src1.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "t1 copy");
            ck(cudaStreamEndCapture(cudaStreamPerThread, &cg), "t1 end");
            ck(cudaGraphInstantiate(&cross_exec, cg, 0), "t1 inst");
            (void) cudaGraphDestroy(cg);
            ck(cudaGraphLaunch(cross_exec, cudaStreamPerThread), "t1 launch");
            ck(cudaStreamSynchronize(cudaStreamPerThread), "t1 sync");
        });
        t1.join();
        check(max_abs_diff(v1, dst.download()) == 0.0f, "t1 cross-thread graph parity");

        std::thread t2([&] {
            cudaGraph_t cg2 = nullptr;
            ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "t2 begin");
            ck(cudaMemcpyAsync(dst.p, src2.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "t2 copy");
            ck(cudaStreamEndCapture(cudaStreamPerThread, &cg2), "t2 end");
            cudaGraphExecUpdateResultInfo cinfo{};
            const cudaError_t ce = cudaGraphExecUpdate(cross_exec, cg2, &cinfo);
            check(ce == cudaErrorGraphExecUpdateFailure && cinfo.result != cudaGraphExecUpdateSuccess,
                  "cross-thread cudaGraphExecUpdate must reject stale creator thread");
            (void) cudaGraphExecDestroy(cross_exec);
            cross_exec = nullptr;
            ck(cudaGraphInstantiate(&cross_exec, cg2, 0), "t2 reinst");
            (void) cudaGraphDestroy(cg2);
            // Same-thread update on t2 must succeed after re-instantiation.
            cudaGraph_t cg3 = nullptr;
            ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "t2 begin 2");
            ck(cudaMemcpyAsync(dst.p, src2.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "t2 copy 2");
            ck(cudaStreamEndCapture(cudaStreamPerThread, &cg3), "t2 end 2");
            cudaGraphExecUpdateResultInfo cinfo2{};
            const cudaError_t ce2 = cudaGraphExecUpdate(cross_exec, cg3, &cinfo2);
            check(ce2 == cudaSuccess && cinfo2.result == cudaGraphExecUpdateSuccess,
                  "same-thread cudaGraphExecUpdate on t2 must succeed");
            (void) cudaGraphDestroy(cg3);
            ck(cudaGraphLaunch(cross_exec, cudaStreamPerThread), "t2 launch");
            ck(cudaStreamSynchronize(cudaStreamPerThread), "t2 sync");
        });
        t2.join();
        check(max_abs_diff(v2, dst.download()) == 0.0f, "t2 re-instantiated graph parity");
        (void) cudaGraphExecDestroy(cross_exec);
    }

    // Cross-thread cudaGraphLaunch replay of a parallel-branch graph on cudaStreamPerThread after the
    // creator/first-launcher thread exits (ROCm 7.1.1 caches raw hip::Stream* in parallel_streams_ and
    // appends in UpdateStreams without clearing). Also explicitly stresses PTDS input/output ordering hazards,
    // repeated back-to-back launches, overlapping live workers, unsynced thread exit, and sibling captures.
    {
        int dev = 0;
        ck(cudaGetDevice(&dev), "parallel replay getDevice");
        cudaStream_t aux1 = nullptr, aux2 = nullptr;
        cudaEvent_t ev_fork = nullptr, ev_j1 = nullptr, ev_j2 = nullptr;
        ck(cudaStreamCreateWithFlags(&aux1, cudaStreamNonBlocking), "aux1");
        ck(cudaStreamCreateWithFlags(&aux2, cudaStreamNonBlocking), "aux2");
        ck(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "ev_fork");
        ck(cudaEventCreateWithFlags(&ev_j1, cudaEventDisableTiming), "ev_j1");
        ck(cudaEventCreateWithFlags(&ev_j2, cudaEventDisableTiming), "ev_j2");

        // Large scratch buffer for a multi-millisecond aux1 compute/copy delay inside par_exec so an
        // un-ordered PTDS copy after cudaGraphLaunch deterministically races ahead of aux1 if relay drain is broken.
        constexpr size_t kDelayFloats = 1u << 21;  // 8 MiB
        DevBuf<float> in(64), out0(64), out1(64), out2(64), staged(64), snap1(64), snap2(64);
        DevBuf<float> delay_g(kDelayFloats), delay_u(kDelayFloats), delay_o(kDelayFloats);
        const auto v_init = rand_vec(64, 121);
        const auto v_next = rand_vec(64, 122);
        const auto v_pipe = rand_vec(64, 123);
        const auto v_live = rand_vec(64, 124);
        const std::vector<float> zeros(64, 0.0f);
        in.upload(v_init);
        out0.upload(zeros);
        out1.upload(zeros);
        out2.upload(zeros);
        staged.upload(v_pipe);
        snap1.upload(zeros);
        snap2.upload(zeros);
        ck(cudaMemset(delay_g.p, 0, kDelayFloats * sizeof(float)), "delay_g zero");
        ck(cudaMemset(delay_u.p, 0, kDelayFloats * sizeof(float)), "delay_u zero");

        auto sleep_host_cb = [](void * ms_ptr) {
            const int ms = *static_cast<const int *>(ms_ptr);
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        };
        int sleep_ms = 12;

        cudaGraphExec_t par_exec = nullptr;
        std::thread t1([&] {
            ck(cudaSetDevice(dev), "par t1 setDevice");
            cudaGraph_t cg = nullptr;
            ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "par t1 begin");
            ck(cudaMemcpyAsync(out0.p, in.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "par main");
            ck(cudaEventRecord(ev_fork, cudaStreamPerThread), "par fork");
            ck(cudaStreamWaitEvent(aux1, ev_fork, 0), "par wait1");
            // Multi-ms GPU work on aux1 before writing out1 to expose any missing post-launch relay drain.
            for (int k = 0; k < 16; ++k) {
                tqllm_cuda::fn_swiglu_f32(delay_g.p, delay_u.p, delay_o.p, int64_t(kDelayFloats), aux1);
            }
            ck(cudaMemcpyAsync(out1.p, out0.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, aux1), "par aux1 copy");
            ck(cudaEventRecord(ev_j1, aux1), "par rec1");
            ck(cudaStreamWaitEvent(aux2, ev_fork, 0), "par wait2");
            ck(cudaMemcpyAsync(out2.p, out0.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, aux2), "par aux2 copy");
            ck(cudaEventRecord(ev_j2, aux2), "par rec2");
            ck(cudaStreamWaitEvent(cudaStreamPerThread, ev_j1, 0), "par join1");
            ck(cudaStreamWaitEvent(cudaStreamPerThread, ev_j2, 0), "par join2");
            ck(cudaStreamEndCapture(cudaStreamPerThread, &cg), "par t1 end");
            ck(cudaGraphInstantiate(&par_exec, cg, 0), "par t1 inst");
            (void) cudaGraphDestroy(cg);
            ck(cudaGraphLaunch(par_exec, cudaStreamPerThread), "par t1 launch");
            ck(cudaStreamSynchronize(cudaStreamPerThread), "par t1 sync");
        });
        t1.join();
        check(max_abs_diff(v_init, out0.download()) == 0.0f, "par t1 out0");
        check(max_abs_diff(v_init, out1.download()) == 0.0f, "par t1 out1");
        check(max_abs_diff(v_init, out2.download()) == 0.0f, "par t1 out2");

        // Churn glibc heap so any dangling hip::Stream* cached by the runtime is overwritten.
        auto churn_heap = [] {
            std::vector<void *> ptrs;
            ptrs.reserve(4096);
            for (int i = 0; i < 4096; ++i) {
                const size_t sz = 32u + size_t((i * 73) % 2048);
                void * p = std::malloc(sz);
                check(p != nullptr, "heap churn malloc");
                std::memset(p, 0x55, sz);
                ptrs.push_back(p);
            }
            for (void * p : ptrs) std::free(p);
        };
        churn_heap();

        // Thread 2 replays par_exec after t1 exited + heap churn, with deliberate cross-stream timing hazards:
        //  - Launch 1 runs aux1 delay -> writes out1 = v_next; snap1 immediately reads out1 on PTDS (proves post-launch ordering).
        //  - PTDS then sleeps 12 ms via host callback before overwriting in = v_pipe; Launch 2 immediately follows
        //    and snap2 captures out1 right after Launch 2 before any subsequent launch (proves pre-launch PTDS drain).
        //  - Finally, 6 repeated launches stress back-to-back replay on the persistent device relay stream.
        in.upload(v_next);
        out0.upload(zeros);
        out1.upload(zeros);
        out2.upload(zeros);
        std::thread t2([&] {
            ck(cudaSetDevice(dev), "par t2 setDevice");
            ck(cudaGraphLaunch(par_exec, cudaStreamPerThread), "par t2 launch 1");
            ck(cudaMemcpyAsync(snap1.p, out1.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "par t2 snap1");
            ck(cudaLaunchHostFunc(cudaStreamPerThread, sleep_host_cb, &sleep_ms), "par t2 pre-launch delay");
            ck(cudaMemcpyAsync(in.p, staged.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "par t2 mid-copy");
            ck(cudaGraphLaunch(par_exec, cudaStreamPerThread), "par t2 launch 2");
            ck(cudaMemcpyAsync(snap2.p, out1.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "par t2 snap2");
            for (int rep = 0; rep < 6; ++rep) {
                ck(cudaGraphLaunch(par_exec, cudaStreamPerThread), "par t2 repeated launch");
            }
            ck(cudaStreamSynchronize(cudaStreamPerThread), "par t2 sync");
        });
        t2.join();
        check(max_abs_diff(v_next, snap1.download()) == 0.0f, "par t2 snap1 (post-launch ordering)");
        check(max_abs_diff(v_pipe, snap2.download()) == 0.0f, "par t2 snap2 (pre-launch ordering)");
        check(max_abs_diff(v_pipe, out0.download()) == 0.0f, "par t2 out0");
        check(max_abs_diff(v_pipe, out1.download()) == 0.0f, "par t2 out1");
        check(max_abs_diff(v_pipe, out2.download()) == 0.0f, "par t2 out2");

        // Overlapping live workers: t_hold launches par_exec and stays alive/idle while t_peer replays the
        // exact same par_exec on PTDS (verifies both hit the same stable device relay stream, avoiding ROCm's
        // UpdateStreams stream mismatch), then t_nosync launches on nullptr and exits without syncing.
        std::mutex ov_mu;
        std::condition_variable ov_cv;
        bool hold_done = false;
        bool release_hold = false;
        in.upload(v_init);
        out0.upload(zeros);
        out1.upload(zeros);
        out2.upload(zeros);
        std::thread t_hold([&] {
            ck(cudaSetDevice(dev), "par t_hold setDevice");
            ck(cudaGraphLaunch(par_exec, cudaStreamPerThread), "par t_hold launch");
            ck(cudaStreamSynchronize(cudaStreamPerThread), "par t_hold sync");
            {
                std::lock_guard<std::mutex> lk(ov_mu);
                hold_done = true;
            }
            ov_cv.notify_one();
            std::unique_lock<std::mutex> lk(ov_mu);
            ov_cv.wait(lk, [&] { return release_hold; });
        });
        {
            std::unique_lock<std::mutex> lk(ov_mu);
            ov_cv.wait(lk, [&] { return hold_done; });
        }
        check(max_abs_diff(v_init, out1.download()) == 0.0f, "par t_hold out1");
        in.upload(v_live);
        out0.upload(zeros);
        out1.upload(zeros);
        out2.upload(zeros);
        std::thread t_peer([&] {
            ck(cudaSetDevice(dev), "par t_peer setDevice");
            ck(cudaGraphLaunch(par_exec, cudaStreamPerThread), "par t_peer launch");
            ck(cudaStreamSynchronize(cudaStreamPerThread), "par t_peer sync");
        });
        t_peer.join();
        check(max_abs_diff(v_live, out0.download()) == 0.0f, "par t_peer out0");
        check(max_abs_diff(v_live, out1.download()) == 0.0f, "par t_peer out1");
        check(max_abs_diff(v_live, out2.download()) == 0.0f, "par t_peer out2");
        {
            std::lock_guard<std::mutex> lk(ov_mu);
            release_hold = true;
        }
        ov_cv.notify_one();
        t_hold.join();

        // Thread exits without syncing PTDS after implicit null-stream launch -> heap churn -> fresh thread
        // replays cleanly on the device-persistent relay stream.
        in.upload(v_init);
        out0.upload(zeros);
        out1.upload(zeros);
        out2.upload(zeros);
        std::thread t_nosync([&] {
            ck(cudaSetDevice(dev), "par t_nosync setDevice");
            ck(cudaGraphLaunch(par_exec, nullptr), "par t_nosync launch");
        });
        t_nosync.join();
        churn_heap();
        std::thread t_after([&] {
            ck(cudaSetDevice(dev), "par t_after setDevice");
            ck(cudaGraphLaunch(par_exec, nullptr), "par t_after launch");
            ck(cudaStreamSynchronize(nullptr), "par t_after sync");
        });
        t_after.join();
        check(max_abs_diff(v_init, out0.download()) == 0.0f, "par t_after out0");
        check(max_abs_diff(v_init, out1.download()) == 0.0f, "par t_after out1");
        check(max_abs_diff(v_init, out2.download()) == 0.0f, "par t_after out2");

        // Independent sibling capture on a non-PTDS stream must not be invalidated when a relayed PTDS
        // graph launches concurrently (both cross-thread and same-thread ThreadLocal capture).
        {
            cudaStream_t cap_s = nullptr;
            ck(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking), "sib cap stream");
            ck(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal), "sib begin");
            ck(cudaMemcpyAsync(snap1.p, staged.p, 64 * sizeof(float), cudaMemcpyDeviceToDevice, cap_s), "sib copy");
            ck(cudaGraphLaunch(par_exec, cudaStreamPerThread), "sib same-thread rel launch");
            std::thread t_rel([&] {
                ck(cudaSetDevice(dev), "sib rel setDevice");
                ck(cudaGraphLaunch(par_exec, cudaStreamPerThread), "sib rel launch");
            });
            t_rel.join();
            cudaGraph_t cap_g = nullptr;
            ck(cudaStreamEndCapture(cap_s, &cap_g), "sib end");
            check(cap_g != nullptr, "sib capture stays valid across concurrent PTDS relay launch");
            cudaGraphExec_t cap_ex = nullptr;
            ck(cudaGraphInstantiate(&cap_ex, cap_g, 0), "sib inst");
            (void) cudaGraphDestroy(cap_g);
            snap1.upload(zeros);
            ck(cudaGraphLaunch(cap_ex, cap_s), "sib launch");
            ck(cudaStreamSynchronize(cap_s), "sib sync");
            check(max_abs_diff(v_pipe, snap1.download()) == 0.0f, "sib replay parity");
            (void) cudaGraphExecDestroy(cap_ex);
            (void) cudaStreamDestroy(cap_s);
        }

        (void) cudaGraphExecDestroy(par_exec);
        (void) cudaEventDestroy(ev_j2);
        (void) cudaEventDestroy(ev_j1);
        (void) cudaEventDestroy(ev_fork);
        (void) cudaStreamDestroy(aux2);
        (void) cudaStreamDestroy(aux1);
    }

    // CUBLAS_COMPUTE_16F with half alpha/beta
    cublasHandle_t bh = nullptr;
    ck_blas(cublasCreate(&bh), "cublasCreate");
    ck_blas(cublasSetStream(bh, s), "cublasSetStream");
    ck_blas(cublasSetMathMode(bh, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
    const int M = 16, N = 8, K = 32;
    auto hA_f = rand_vec(M * K, 201, 0.5f);
    auto hB_f = rand_vec(K * N, 202, 0.5f);
    std::vector<__half> hA(M * K), hB(K * N), hC(M * N, __float2half(1.0f));
    for (int i = 0; i < M * K; ++i) hA[i] = __float2half(hA_f[i]);
    for (int i = 0; i < K * N; ++i) hB[i] = __float2half(hB_f[i]);
    DevBuf<__half> dA(M * K), dB(K * N), dC(M * N);
    dA.upload(hA);
    dB.upload(hB);
    dC.upload(hC);
    const __half alpha = __float2half(1.5f);
    const __half beta = __float2half(0.5f);
    ck_blas(cublasGemmEx(bh, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha,
                         dA.p, CUDA_R_16F, M, dB.p, CUDA_R_16F, K, &beta,
                         dC.p, CUDA_R_16F, M, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT),
            "cublasGemmEx CUBLAS_COMPUTE_16F");
    ck(cudaStreamSynchronize(s), "blas sync");
    auto out = dC.download();
    float err = 0.0f;
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += __half2float(hA[i + k * M]) * __half2float(hB[k + j * K]);
            }
            const float ref = 1.5f * acc + 0.5f * 1.0f;
            accum_err(err, __half2float(out[i + j * M]), ref, "CUBLAS_COMPUTE_16F");
        }
    }
    check(err < 2e-2f, "CUBLAS_COMPUTE_16F GEMM parity");
    (void) cublasDestroy(bh);
    (void) cudaStreamDestroy(s);
    std::printf("ok: shims (graph_update + CUBLAS_COMPUTE_16F err=%.4g)\n", err);
}

// 3. Q8E fused projections (kq_i8h_swiglu, kq_i8h_split, i8h_matvec_fast_pair)
void test_q8e_fused() {
    auto run_case = [](int rows, int k, int ncols) {
        std::mt19937 rng(300 + rows + k + ncols);
        std::uniform_int_distribution<int> qdist(-120, 120);
        std::uniform_real_distribution<float> sdist(0.01f, 0.05f);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        const int nb = k / 32;

        std::vector<int8_t> wg(rows * k), wu(rows * k);
        std::vector<__half> sg(rows * nb), su(rows * nb);
        for (int i = 0; i < rows * k; ++i) {
            wg[i] = int8_t(qdist(rng));
            wu[i] = int8_t(qdist(rng));
        }
        for (int i = 0; i < rows * nb; ++i) {
            sg[i] = __float2half(sdist(rng));
            su[i] = __float2half(sdist(rng));
        }
        std::vector<__half> xh(ncols * k);
        for (int i = 0; i < ncols * k; ++i) xh[i] = __float2half(xdist(rng));

        DevBuf<int8_t> dwg(wg.size()), dwu(wu.size());
        DevBuf<__half> dsg(sg.size()), dsu(su.size()), dx(xh.size()), dyh(rows * ncols);
        DevBuf<float> dy(rows * ncols), dya(rows * ncols), dyb(rows * ncols);
        dwg.upload(wg); dwu.upload(wu); dsg.upload(sg); dsu.upload(su); dx.upload(xh);

        check(tqllm_cuda::volta::kq_i8h_swiglu(dwg.p, dsg.p, dwu.p, dsu.p, dx.p, dy.p, dyh.p, rows, k, ncols, nullptr),
              "kq_i8h_swiglu returned false");
        tqllm_cuda::i8h_matvec_fast_pair(dwg.p, dsg.p, dwu.p, dsu.p, dx.p, dya.p, dyb.p, rows, k, ncols, nullptr);
        ck(cudaDeviceSynchronize(), "q8e sync");

        auto got_sw = dy.download();
        auto got_swh = dyh.download();
        auto got_a = dya.download();
        auto got_b = dyb.download();

        float max_sw = 0.0f, max_swh = 0.0f, max_pair = 0.0f;
        for (int c = 0; c < ncols; ++c) {
            for (int r = 0; r < rows; ++r) {
                float ag = 0.0f, au = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    const float dg = __half2float(sg[r * nb + b]);
                    const float du = __half2float(su[r * nb + b]);
                    float pg = 0.0f, pu = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        const float xv = __half2float(xh[c * k + b * 32 + j]);
                        pg += float(wg[r * k + b * 32 + j]) * xv;
                        pu += float(wu[r * k + b * 32 + j]) * xv;
                    }
                    ag += pg * dg;
                    au += pu * du;
                }
                const float ref_sw = silu(ag) * au;
                const size_t idx = size_t(c) * rows + r;
                accum_err(max_sw, got_sw[idx], ref_sw, "kq_i8h_swiglu f32");
                accum_err(max_swh, __half2float(got_swh[idx]), __half2float(__float2half_rn(ref_sw)), "kq_i8h_swiglu f16");
                accum_err(max_pair, got_a[idx], ag, "i8h_matvec_fast_pair a");
                accum_err(max_pair, got_b[idx], au, "i8h_matvec_fast_pair b");
            }
        }
        check(max_sw < 5e-2f && max_swh < 5e-2f && max_pair < 5e-2f, "q8e swiglu/pair parity");

        // Test kq_i8h_split
        const int lr = rows - 4, streams = 4;
        DevBuf<__half> dlowh(size_t(ncols) * lr);
        DevBuf<float> dinj(size_t(ncols) * streams);
        check(tqllm_cuda::volta::kq_i8h_split(dwg.p, dsg.p, dx.p, dlowh.p, dinj.p, lr, streams, k, ncols, nullptr),
              "kq_i8h_split returned false");
        ck(cudaDeviceSynchronize(), "q8e split sync");
        auto got_low = dlowh.download();
        auto got_inj = dinj.download();
        float max_sp = 0.0f;
        for (int c = 0; c < ncols; ++c) {
            for (int r = 0; r < rows; ++r) {
                const float ag = got_a[size_t(c) * rows + r];
                if (r < lr) {
                    const float ref = silu(ag / float(streams));
                    accum_err(max_sp, __half2float(got_low[size_t(c) * lr + r]), ref, "kq_i8h_split low");
                } else {
                    accum_err(max_sp, got_inj[size_t(c) * streams + (r - lr)], ag, "kq_i8h_split inj");
                }
            }
        }
        check(max_sp < 5e-2f, "kq_i8h_split parity");
    };
    run_case(36, 128, 1);
    run_case(40, 2048, 5);
    run_case(36, 128, 19);
    std::printf("ok: q8e_fused (swiglu + split + pair)\n");
}

// 4. HC ops + hc_up_mix_rs_h (WMMA) + Fp8Gemm prequant
void test_hc_and_fp8() {
    const int H = 256, C = 4, LR = 64, N = 16;
    auto h_res = rand_vec(N * C * H, 401, 0.5f);
    auto h_gamma = rand_vec(C * H, 402, 0.5f);
    for (float & g : h_gamma) g = std::fabs(g) + 0.5f;
    auto h_up = rand_vec(C * H * LR, 403, 0.25f);
    auto h_low = rand_vec(N * LR, 404, 0.5f);
    std::vector<__nv_bfloat16> h_res_b(h_res.size());
    for (size_t i = 0; i < h_res.size(); ++i) h_res_b[i] = f_to_bf16(h_res[i]);
    std::vector<__half> h_up_h(h_up.size()), h_low_h(h_low.size());
    for (size_t i = 0; i < h_up.size(); ++i) h_up_h[i] = __float2half(h_up[i]);
    for (size_t i = 0; i < h_low.size(); ++i) h_low_h[i] = __float2half(h_low[i]);

    DevBuf<float> d_res(h_res.size()), d_gamma(C * H), d_rs(N * C), d_rs_b(N * C);
    DevBuf<__half> d_nh(N * C * H), d_up_h(h_up_h.size()), d_low_h(h_low_h.size()), d_mix_h(N * H);
    DevBuf<__nv_bfloat16> d_res_b(h_res_b.size()), d_mix_b(N * H);
    d_res.upload(h_res); d_res_b.upload(h_res_b); d_gamma.upload(h_gamma);
    d_up_h.upload(h_up_h); d_low_h.upload(h_low_h);

    const float eps = 1e-6f;
    tqllm_cuda::hc_norm_rs_h(d_res.p, d_gamma.p, d_rs.p, d_nh.p, H, C, N, eps, nullptr);
    tqllm_cuda::hc_norm_rs_h(d_res_b.p, d_gamma.p, d_rs_b.p, d_nh.p, H, C, N, eps, nullptr);
    tqllm_cuda::hc_up_mix_rs_h(d_up_h.p, d_low_h.p, d_res_b.p, d_rs_b.p, d_gamma.p, H, C, LR, N, d_mix_h.p, d_mix_b.p, nullptr);
    ck(cudaDeviceSynchronize(), "hc sync");

    auto got_rs = d_rs.download();
    auto got_mix_h = d_mix_h.download();
    auto got_mix_b = d_mix_b.download();
    std::vector<float> got_mix(N * H), ref_mix(N * H, 0.0f);
    for (int i = 0; i < N * H; ++i) got_mix[i] = bf16_val(got_mix_b[i]);
    for (int t = 0; t < N; ++t) {
        std::vector<float> inv(C), inv_b(C);
        for (int s = 0; s < C; ++s) {
            float ss = 0.0f, ssb = 0.0f;
            for (int j = 0; j < H; ++j) {
                const float v = h_res[(t * C + s) * H + j];
                const float vb = bf16_val(h_res_b[(t * C + s) * H + j]);
                ss += v * v;
                ssb += vb * vb;
            }
            inv[s] = 1.0f / std::sqrt(ss / float(H) + eps);
            inv_b[s] = 1.0f / std::sqrt(ssb / float(H) + eps);
            check(std::fabs(got_rs[t * C + s] - inv[s]) < 1e-4f, "hc_norm_rs_h rs parity");
        }
        for (int j = 0; j < H; ++j) {
            float sum = 0.0f;
            for (int s = 0; s < C; ++s) {
                float acc = 0.0f;
                const int row = s * H + j;
                for (int k = 0; k < LR; ++k) {
                    acc += __half2float(h_up_h[row * LR + k]) * __half2float(h_low_h[t * LR + k]);
                }
                const float gate = 1.0f / (1.0f + std::exp(-acc));
                const float xn = bf16_val(h_res_b[(t * C + s) * H + j]) * inv_b[s] * h_gamma[s * H + j];
                sum += xn * gate;
            }
            const float out_j = sum / float(C);
            ref_mix[t * H + j] = out_j;
            check(std::fabs(__half2float(got_mix_h[t * H + j]) - out_j) < 2e-2f, "hc_up_mix_rs_h FP16 out parity");
        }
    }
    const float mix_err = max_abs_diff(got_mix, ref_mix);
    check(mix_err < 2e-2f, "hc_up_mix_rs_h WMMA parity");

    // 4-stream hc_combine_norm_rs_h: distinct stream magnitudes (exposes ws[0] WAR race) + in-place aliasing (out == residual)
    {
        auto h_res4 = rand_vec(size_t(N) * C * H, 405, 0.5f);
        const float scales[4] = {0.01f, 1.0f, 40.0f, 0.25f};
        for (int t = 0; t < N; ++t) {
            for (int s = 0; s < C; ++s) {
                for (int j = 0; j < H; ++j) h_res4[(t * C + s) * H + j] *= scales[s];
            }
        }
        auto h_blk = rand_vec(size_t(N) * H, 406, 0.5f);
        auto h_inj = rand_vec(size_t(N) * C, 407, 1.0f);
        DevBuf<float> d_r_in(h_res4.size()), d_r_oop(h_res4.size()), d_r_ip(h_res4.size());
        DevBuf<float> d_blk(h_blk.size()), d_inj(h_inj.size()), d_rs_oop(N * C), d_rs_ip(N * C);
        DevBuf<__half> d_nh_oop(h_res4.size()), d_nh_ip(h_res4.size());
        d_r_in.upload(h_res4);
        d_r_ip.upload(h_res4);
        d_blk.upload(h_blk);
        d_inj.upload(h_inj);
        tqllm_cuda::hc_combine_norm_rs_h(d_r_in.p, d_blk.p, d_inj.p, d_r_oop.p, d_gamma.p, d_rs_oop.p, d_nh_oop.p,
                                         H, C, N, eps, nullptr);
        tqllm_cuda::hc_combine_norm_rs_h(d_r_ip.p, d_blk.p, d_inj.p, d_r_ip.p, d_gamma.p, d_rs_ip.p, d_nh_ip.p,
                                         H, C, N, eps, nullptr);
        ck(cudaDeviceSynchronize(), "hc_combine_norm_rs_h 4-stream sync");
        auto got_r_oop = d_r_oop.download();
        auto got_r_ip = d_r_ip.download();
        auto got_rs_oop = d_rs_oop.download();
        auto got_rs_ip = d_rs_ip.download();
        auto got_nh_oop = d_nh_oop.download();
        auto got_nh_ip = d_nh_ip.download();
        check(std::memcmp(got_r_oop.data(), got_r_ip.data(), got_r_oop.size() * sizeof(float)) == 0,
              "hc_combine_norm_rs_h in-place residual bit-exact");
        check(std::memcmp(got_rs_oop.data(), got_rs_ip.data(), got_rs_oop.size() * sizeof(float)) == 0,
              "hc_combine_norm_rs_h in-place rs bit-exact");
        check(std::memcmp(got_nh_oop.data(), got_nh_ip.data(), got_nh_oop.size() * sizeof(__half)) == 0,
              "hc_combine_norm_rs_h in-place nh bit-exact");
        float cnr_err = 0.0f;
        for (int t = 0; t < N; ++t) {
            for (int s = 0; s < C; ++s) {
                const float sc = 2.0f / (1.0f + std::exp(-h_inj[t * C + s] / float(C)));
                float ss = 0.0f;
                for (int j = 0; j < H; ++j) {
                    const float v = h_res4[(t * C + s) * H + j] + h_blk[t * H + j] * sc;
                    accum_err(cnr_err, got_r_oop[(t * C + s) * H + j], v, "hc_combine_norm_rs_h res");
                    ss += v * v;
                }
                const float inv = 1.0f / std::sqrt(ss / float(H) + eps);
                accum_err(cnr_err, got_rs_oop[t * C + s], inv, "hc_combine_norm_rs_h rs");
                for (int j = 0; j < H; ++j) {
                    const float v = h_res4[(t * C + s) * H + j] + h_blk[t * H + j] * sc;
                    const float ref = v * inv * h_gamma[s * H + j];
                    accum_err(cnr_err, __half2float(got_nh_oop[(t * C + s) * H + j]), ref, "hc_combine_norm_rs_h nh");
                }
            }
        }
        check(cnr_err < 2e-2f, "hc_combine_norm_rs_h 4-stream parity");
    }

    // Fp8Gemm test (gfx12xx RDNA4): quant_x + fused hc_norm_rs_h prequant MXFP8 path
    if (tqllm_cuda::Fp8Gemm::mxfp8_supported()) {
        tqllm_cuda::Fp8Gemm fp8;
        const int M = 64, K = C * H, Tokens = N;
        fp8.init(size_t(M) * K, size_t(Tokens) * K, M, Tokens, size_t(4) << 20);
        auto hW_f = rand_vec(M * K, 410, 0.5f);
        auto hX_f = rand_vec(Tokens * K, 411, 0.5f);
        std::vector<__half> hW(M * K), hX(Tokens * K);
        for (int i = 0; i < M * K; ++i) hW[i] = __float2half(hW_f[i]);
        for (int i = 0; i < Tokens * K; ++i) hX[i] = __float2half(hX_f[i]);
        DevBuf<__half> dW(M * K), dX(Tokens * K);
        DevBuf<float> dY(Tokens * M), dYp(Tokens * M);
        DevBuf<__nv_bfloat16> dYb(Tokens * M);
        dW.upload(hW); dX.upload(hX);

        fp8.quant_x(dX.p, K, Tokens, K, nullptr);
        fp8.gemm_f32(dW.p, dW.p, M, K, Tokens, dY.p, M, nullptr);
        fp8.gemm_bf16(dW.p, dW.p, M, K, Tokens, dYb.p, M, nullptr);
        ck(cudaDeviceSynchronize(), "fp8 sync");
        auto got_y = dY.download();
        auto got_yb = dYb.download();
        float max_e = 0.0f, max_eb = 0.0f;
        for (int t = 0; t < Tokens; ++t) {
            for (int r = 0; r < M; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += __half2float(hW[r * K + k]) * __half2float(hX[t * K + k]);
                accum_err(max_e, got_y[t * M + r], acc, "Fp8Gemm gemm_f32");
                accum_err(max_eb, bf16_val(got_yb[t * M + r]), acc, "Fp8Gemm gemm_bf16");
            }
        }
        check(max_e < 1.2f && max_eb < 1.2f, "Fp8Gemm gemm_f32 / gemm_bf16 parity");

        // Fused hc_norm_rs_h -> prepare_prequant_x -> Fp8Gemm::gemm_f32 parity
        uint8_t * x8 = nullptr, * mx_sx = nullptr;
        check(fp8.prepare_prequant_x(Tokens, K, &x8, &mx_sx), "prepare_prequant_x");
        tqllm_cuda::hc_norm_rs_h(d_res.p, d_gamma.p, d_rs.p, d_nh.p, H, C, Tokens, eps, nullptr, nullptr, x8, mx_sx);
        fp8.gemm_f32(dW.p, dW.p, M, K, Tokens, dYp.p, M, nullptr);
        // Compare against un-fused quant_x(d_nh.p)
        fp8.quant_x(d_nh.p, K, Tokens, K, nullptr);
        fp8.gemm_f32(dW.p, dW.p, M, K, Tokens, dY.p, M, nullptr);
        ck(cudaDeviceSynchronize(), "fp8 prequant sync");
        const float pq_diff = max_abs_diff(dYp.download(), dY.download());
        check(pq_diff < 1e-1f, "fused MXFP8 prequant vs quant_x parity");

        fp8.evict_res_to(0);
        check(fp8.resident_used() == 0, "Fp8Gemm evict_res_to(0)");
        fp8.shrink_to(size_t(32) * 128, size_t(16) * 128, 32, 16, 0, tqllm_cuda::Fp8Gemm::kCompactWsBytes);
        std::printf("ok: hc_and_fp8 (hc_up_mix_err=%.4g, fp8_err=%.4g, prequant_diff=%.4g)\n", mix_err, max_e, pq_diff);
    } else {
        std::printf("ok: hc_and_fp8 (hc_up_mix_err=%.4g, fp8 skipped on non-gfx12)\n", mix_err);
    }
}

// 5. GDN (decode, KH prefill, WY prefill, fused, tree)
void test_gdn() {
    const int KH = 2, VH = 4, D = 128;
    const int qkv_c = (2 * KH + VH) * D;
    auto cpu_gdn = [&](const std::vector<float> & qkv, const std::vector<float> & alpha,
                       const std::vector<float> & beta, const std::vector<float> & neg_a,
                       const std::vector<float> & bias, std::vector<float> state, int n, bool grouped,
                       std::vector<float> & out, std::vector<float> & next_state) {
        out.assign(size_t(n) * VH * D, 0.0f);
        const float eps = 1e-6f;
        const float inv_sd = 1.0f / std::sqrt(float(D));
        for (int t = 0; t < n; ++t) {
            for (int h = 0; h < VH; ++h) {
                const int kh = grouped ? (h / (VH / KH)) : (h % KH);
                const float * q = qkv.data() + size_t(t) * qkv_c + kh * D;
                const float * k = qkv.data() + size_t(t) * qkv_c + (KH + kh) * D;
                const float * v = qkv.data() + size_t(t) * qkv_c + (2 * KH + h) * D;
                float qn = 0.0f, kn = 0.0f;
                for (int i = 0; i < D; ++i) { qn += q[i] * q[i]; kn += k[i] * k[i]; }
                const float qs = inv_sd / std::sqrt(std::max(qn, eps * eps));
                const float ks = 1.0f / std::sqrt(std::max(kn, eps * eps));
                const float a = alpha[t * VH + h] + bias[h];
                const float sp = a > 20.0f ? a : std::log1p(std::exp(a));
                const float g = std::exp(neg_a[h] * sp);
                const float b = 1.0f / (1.0f + std::exp(-beta[t * VH + h]));
                float * st = state.data() + size_t(h) * D * D;
                for (int vi = 0; vi < D; ++vi) {
                    float pred = 0.0f;
                    for (int ki = 0; ki < D; ++ki) {
                        st[vi * D + ki] *= g;
                        pred += st[vi * D + ki] * (k[ki] * ks);
                    }
                    const float delta = b * (v[vi] - pred);
                    float o = 0.0f;
                    for (int ki = 0; ki < D; ++ki) {
                        st[vi * D + ki] += delta * (k[ki] * ks);
                        o += st[vi * D + ki] * (q[ki] * qs);
                    }
                    out[(size_t(t) * VH + h) * D + vi] = o;
                }
            }
        }
        next_state = std::move(state);
    };

    // N = 73 >= 64 (non-multiple of 8/16) so KH and WY prefill kernels and tails actually run.
    const int N = 73;
    auto qkv = rand_vec(N * qkv_c, 501, 0.4f);
    // Inject near-zero Q/K on token 5 to exercise fmaxf(norm_sq, eps * eps).
    for (int i = 0; i < 2 * KH * D; ++i) qkv[size_t(5) * qkv_c + i] = 1e-8f;
    auto alpha = rand_vec(N * VH, 502, 0.5f);
    auto beta = rand_vec(N * VH, 503, 0.5f);
    auto neg_a = rand_vec(VH, 504, 0.2f);
    for (float & x : neg_a) x = -std::fabs(x) - 0.1f;
    auto bias = rand_vec(VH, 505, 0.2f);
    auto state0 = rand_vec(VH * D * D, 506, 0.1f);

    std::vector<float> ref_out, ref_next;
    cpu_gdn(qkv, alpha, beta, neg_a, bias, state0, N, true, ref_out, ref_next);

    DevBuf<float> d_qkv(qkv.size()), d_a(alpha.size()), d_b(beta.size()), d_na(VH), d_bi(VH);
    DevBuf<float> d_st(state0.size()), d_nx(state0.size()), d_out(ref_out.size());
    d_qkv.upload(qkv); d_a.upload(alpha); d_b.upload(beta); d_na.upload(neg_a); d_bi.upload(bias); d_st.upload(state0);

    // Test KH prefill path (N = 73 >= 64)
    tqllm_cuda::fn_gdn_set_kh(1);
    tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_out.p, KH, VH, D, N, 1e-6f, nullptr, false, true);
    ck(cudaDeviceSynchronize(), "gdn kh sync");
    const float kh_oerr = max_abs_diff(d_out.download(), ref_out);
    const float kh_serr = max_abs_diff(d_nx.download(), ref_next);
    check(kh_oerr < 2e-4f && kh_serr < 2e-4f, "fn_gdn KH prefill parity");

    // Test WY chunked prefill path (C=16, VS=32, N = 73 >= 64)
    tqllm_cuda::fn_gdn_set_kh(0);
    tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_out.p, KH, VH, D, N, 1e-6f, nullptr, false, true);
    ck(cudaDeviceSynchronize(), "gdn wy sync");
    tqllm_cuda::fn_gdn_set_kh(1);
    const float wy_oerr = max_abs_diff(d_out.download(), ref_out);
    const float wy_serr = max_abs_diff(d_nx.download(), ref_next);
    check(wy_oerr < 3e-4f && wy_serr < 3e-4f, "fn_gdn WY prefill parity");

    // Single-sequence fn_gdn vs fn_gdn_multi bit-exact parity at n = 16, 17, 63 (under chunked threshold)
    for (int m : {16, 17, 63}) {
        DevBuf<float> d_o1(size_t(m) * VH * D), d_o2(size_t(m) * VH * D), d_s1(state0.size()), d_s2(state0.size());
        tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_s1.p, d_o1.p,
                           KH, VH, D, m, 1e-6f, nullptr, false, true);
        tqllm_cuda::GdnSeqs seqs{};
        seqs.count = 1;
        seqs.off[0] = 0;
        seqs.n[0] = m;
        seqs.state[0] = d_st.p;
        seqs.next[0] = d_s2.p;
        tqllm_cuda::fn_gdn_multi(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, seqs, d_o2.p,
                                 KH, VH, D, 1e-6f, nullptr, true);
        ck(cudaDeviceSynchronize(), "gdn single vs multi sync");
        auto o1 = d_o1.download(), o2 = d_o2.download();
        auto s1 = d_s1.download(), s2 = d_s2.download();
        check(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0, "fn_gdn vs fn_gdn_multi out bit-exact");
        check(std::memcmp(s1.data(), s2.data(), s1.size() * sizeof(float)) == 0, "fn_gdn vs fn_gdn_multi state bit-exact");
    }

    // Fused conv + GDN vs unfused ple_conv + fn_gdn parity
    {
        const int FN = 6, TAPS = 4;
        auto h_hist = rand_vec(size_t(TAPS - 1) * qkv_c, 507, 0.3f);
        auto h_cw = rand_vec(size_t(qkv_c) * TAPS, 508, 0.3f);
        DevBuf<float> d_hist(h_hist.size()), d_cw(h_cw.size());
        DevBuf<float> d_nh_u(h_hist.size()), d_nh_f(h_hist.size());
        DevBuf<float> d_co_u(size_t(FN) * qkv_c), d_co_f(size_t(FN) * qkv_c);
        DevBuf<float> d_st_u(state0.size()), d_st_f(state0.size());
        DevBuf<float> d_o_u(size_t(FN) * VH * D), d_o_f(size_t(FN) * VH * D);
        d_hist.upload(h_hist); d_cw.upload(h_cw);
        tqllm_cuda::ple_conv(d_qkv.p, d_hist.p, d_cw.p, d_co_u.p, d_nh_u.p, qkv_c, FN, TAPS, 1, nullptr);
        tqllm_cuda::fn_gdn(d_co_u.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_st_u.p, d_o_u.p,
                           KH, VH, D, FN, 1e-6f, nullptr, false, true);
        tqllm_cuda::fn_gdn_fused(d_qkv.p, d_hist.p, d_cw.p, d_nh_f.p, d_co_f.p,
                                 d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_st_f.p, d_o_f.p,
                                 KH, VH, D, FN, 1e-6f, nullptr, false, true);
        ck(cudaDeviceSynchronize(), "gdn fused sync");
        check(max_abs_diff(d_o_f.download(), d_o_u.download()) < 1e-4f, "fn_gdn_fused out parity");
        check(max_abs_diff(d_st_f.download(), d_st_u.download()) < 1e-4f, "fn_gdn_fused state parity");
        check(max_abs_diff(d_nh_f.download(), d_nh_u.download()) < 1e-4f, "fn_gdn_fused next_history parity");
    }

    // Concurrent dual-stream GDN isolation + side-stream graph capture (reserved decode scratch, zero capture alloc)
    {
        auto qkv2 = rand_vec(N * qkv_c, 521, 0.4f);
        auto alpha2 = rand_vec(N * VH, 522, 0.5f);
        auto beta2 = rand_vec(N * VH, 523, 0.5f);
        auto state2 = rand_vec(VH * D * D, 524, 0.1f);
        std::vector<float> ref_out2, ref_next2, ref_dec2_o, ref_dec2_s;
        cpu_gdn(qkv2, alpha2, beta2, neg_a, bias, state2, N, true, ref_out2, ref_next2);
        cpu_gdn(qkv2, alpha2, beta2, neg_a, bias, state2, 4, true, ref_dec2_o, ref_dec2_s);

        DevBuf<float> d_qkv2(qkv2.size()), d_a2(alpha2.size()), d_b2(beta2.size()), d_st2(state2.size());
        DevBuf<float> d_nx2(state2.size()), d_out2(ref_out2.size()), d_dec2_o(ref_dec2_o.size());
        d_qkv2.upload(qkv2); d_a2.upload(alpha2); d_b2.upload(beta2); d_st2.upload(state2);

        cudaStream_t s1 = nullptr, s2 = nullptr;
        ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "gdn s1 create");
        ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "gdn s2 create");
        tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_out.p,
                           KH, VH, D, N, 1e-6f, s1, false, true);
        tqllm_cuda::fn_gdn(d_qkv2.p, d_a2.p, d_b2.p, d_na.p, d_bi.p, d_st2.p, d_nx2.p, d_out2.p,
                           KH, VH, D, N, 1e-6f, s2, false, true);
        ck(cudaStreamSynchronize(s1), "gdn s1 sync");
        ck(cudaStreamSynchronize(s2), "gdn s2 sync");
        check(max_abs_diff(d_out.download(), ref_out) < 2e-4f && max_abs_diff(d_nx.download(), ref_next) < 2e-4f,
              "gdn concurrent s1 parity");
        check(max_abs_diff(d_out2.download(), ref_out2) < 2e-4f && max_abs_diff(d_nx2.download(), ref_next2) < 2e-4f,
              "gdn concurrent s2 parity");

        // Side-stream decode capture on a brand-new stream s3 must succeed using the pre-allocated decode reserve.
        cudaStream_t s3 = nullptr;
        ck(cudaStreamCreateWithFlags(&s3, cudaStreamNonBlocking), "gdn s3 create");
        cudaGraph_t cg = nullptr;
        cudaGraphExec_t cexec = nullptr;
        ck(cudaStreamBeginCapture(s3, cudaStreamCaptureModeThreadLocal), "gdn side capture begin");
        tqllm_cuda::fn_gdn(d_qkv2.p, d_a2.p, d_b2.p, d_na.p, d_bi.p, d_st2.p, d_nx2.p, d_dec2_o.p,
                           KH, VH, D, 4, 1e-6f, s3, false, true);
        ck(cudaStreamEndCapture(s3, &cg), "gdn side capture end");
        ck(cudaGraphInstantiate(&cexec, cg, 0), "gdn side capture inst");
        ck(cudaGraphLaunch(cexec, s3), "gdn side capture launch");
        ck(cudaStreamSynchronize(s3), "gdn side capture sync");
        check(max_abs_diff(d_dec2_o.download(), ref_dec2_o) < 1e-4f && max_abs_diff(d_nx2.download(), ref_dec2_s) < 1e-4f,
              "gdn side-stream captured decode parity");
        (void) cudaGraphExecDestroy(cexec);
        (void) cudaGraphDestroy(cg);
        (void) cudaStreamDestroy(s3);
        (void) cudaStreamDestroy(s2);
        (void) cudaStreamDestroy(s1);
    }

    // Test decode N = 4
    std::vector<float> ref_dec_o, ref_dec_s;
    cpu_gdn(qkv, alpha, beta, neg_a, bias, state0, 4, true, ref_dec_o, ref_dec_s);
    DevBuf<float> d_dec_o(ref_dec_o.size());
    tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_dec_o.p, KH, VH, D, 4, 1e-6f, nullptr, false, true);
    ck(cudaDeviceSynchronize(), "gdn dec sync");
    check(max_abs_diff(d_dec_o.download(), ref_dec_o) < 1e-4f && max_abs_diff(d_nx.download(), ref_dec_s) < 1e-4f,
          "fn_gdn decode N=4 parity");

    // Test fn_gdn_tree with branching parent array {-1, 0, 1, 0, 3}
    const int TN = 5;
    std::vector<int> par = {-1, 0, 1, 0, 3};
    DevBuf<int> d_par(TN);
    d_par.upload(par);
    DevBuf<float> d_tree_o(size_t(TN) * VH * D), d_qk_ws(size_t(TN) * 2 * KH * D), d_g_ws(size_t(TN) * VH * 2);
    tqllm_cuda::fn_gdn_tree(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_tree_o.p, d_par.p, d_qk_ws.p, d_g_ws.p,
                            KH, VH, D, TN, 1e-6f, nullptr, false);
    ck(cudaDeviceSynchronize(), "gdn tree sync");
    auto got_tree = d_tree_o.download();
    // Node 4 follows path 0 -> 3 -> 4 (fn_gdn_tree uses non-grouped GGUF key-head mapping)
    std::vector<float> p_qkv(3 * qkv_c), p_a(3 * VH), p_b(3 * VH);
    const int path[3] = {0, 3, 4};
    for (int s = 0; s < 3; ++s) {
        std::copy_n(qkv.data() + path[s] * qkv_c, qkv_c, p_qkv.data() + s * qkv_c);
        std::copy_n(alpha.data() + path[s] * VH, VH, p_a.data() + s * VH);
        std::copy_n(beta.data() + path[s] * VH, VH, p_b.data() + s * VH);
    }
    std::vector<float> path_o, path_s;
    cpu_gdn(p_qkv, p_a, p_b, neg_a, bias, state0, 3, false, path_o, path_s);
    std::vector<float> got_n4(got_tree.begin() + 4 * VH * D, got_tree.begin() + 5 * VH * D);
    std::vector<float> ref_n4(path_o.begin() + 2 * VH * D, path_o.begin() + 3 * VH * D);
    check(max_abs_diff(got_n4, ref_n4) < 1e-4f, "fn_gdn_tree branch parity");

    // Multi-thread fn_gdn_release_workspaces() isolation: thread 1 releasing its prefill workspace
    // must free only its own caller slot and leave thread 2's prefill buffer live and intact.
    {
        const int chunks = (N + 15) / 16;
        const size_t per = size_t(VH) * size_t(chunks);
        const size_t wbuf_floats = per * 16u * size_t(D) * 2u + per * 256u + per * 16u;
        const size_t wbuf_bytes = wbuf_floats * sizeof(float);

        int dev = 0;
        ck(cudaGetDevice(&dev), "gdn release-iso getDevice");
        auto qkv2 = rand_vec(N * qkv_c, 531, 0.4f);
        auto alpha2 = rand_vec(N * VH, 532, 0.5f);
        auto beta2 = rand_vec(N * VH, 533, 0.5f);
        auto state2 = rand_vec(VH * D * D, 534, 0.1f);
        std::vector<float> ref_out2, ref_next2;
        cpu_gdn(qkv2, alpha2, beta2, neg_a, bias, state2, N, true, ref_out2, ref_next2);
        DevBuf<float> d_qkv2(qkv2.size()), d_a2(alpha2.size()), d_b2(beta2.size()), d_st2(state2.size());
        DevBuf<float> d_nx2(state2.size()), d_out2(ref_out2.size());
        d_qkv2.upload(qkv2); d_a2.upload(alpha2); d_b2.upload(beta2); d_st2.upload(state2);

        tqllm_cuda::fn_gdn_set_kh(0);  // force WY path so both threads allocate prefill wbuf
        tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_out.p,
                           KH, VH, D, N, 1e-6f, nullptr, false, true);
        ck(cudaStreamSynchronize(cudaStreamPerThread), "gdn t1 wy prep sync");
        const size_t bytes_t1 = tqllm_cuda::fn_gdn_workspace_bytes();

        std::mutex iso_mu;
        std::condition_variable iso_cv;
        bool t2_launched = false;
        bool t1_released = false;
        bool t2_ok = false;
        size_t bytes_after_t2_second = 0;

        std::thread t2([&]() {
            bool launched_ok = false;
            try {
                if (cudaSetDevice(dev) == cudaSuccess) {
                    tqllm_cuda::fn_gdn(d_qkv2.p, d_a2.p, d_b2.p, d_na.p, d_bi.p, d_st2.p, d_nx2.p, d_out2.p,
                                       KH, VH, D, N, 1e-6f, nullptr, false, true);
                    launched_ok = true;
                }
            } catch (...) {
                launched_ok = false;
            }
            {
                std::lock_guard<std::mutex> lk(iso_mu);
                t2_launched = true;
            }
            iso_cv.notify_one();
            {
                std::unique_lock<std::mutex> lk(iso_mu);
                iso_cv.wait(lk, [&]() { return t1_released; });
            }
            if (!launched_ok) return;
            try {
                if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return;
                if (max_abs_diff(d_out2.download(), ref_out2) >= 3e-4f ||
                    max_abs_diff(d_nx2.download(), ref_next2) >= 3e-4f) return;
                if (cudaMemsetAsync(d_out2.p, 0, d_out2.n * sizeof(float), cudaStreamPerThread) != cudaSuccess ||
                    cudaMemsetAsync(d_nx2.p, 0, d_nx2.n * sizeof(float), cudaStreamPerThread) != cudaSuccess) return;
                tqllm_cuda::fn_gdn(d_qkv2.p, d_a2.p, d_b2.p, d_na.p, d_bi.p, d_st2.p, d_nx2.p, d_out2.p,
                                   KH, VH, D, N, 1e-6f, nullptr, false, true);
                if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return;
                bytes_after_t2_second = tqllm_cuda::fn_gdn_workspace_bytes();
                if (max_abs_diff(d_out2.download(), ref_out2) >= 3e-4f ||
                    max_abs_diff(d_nx2.download(), ref_next2) >= 3e-4f) return;
                tqllm_cuda::fn_gdn_release_workspaces();
                t2_ok = true;
            } catch (...) {
                t2_ok = false;
            }
        });

        {
            std::unique_lock<std::mutex> lk(iso_mu);
            iso_cv.wait(lk, [&]() { return t2_launched; });
        }
        const size_t bytes_both = tqllm_cuda::fn_gdn_workspace_bytes();

        // Thread 1 releases only its own caller slot; thread 2's buffer must remain live.
        tqllm_cuda::fn_gdn_release_workspaces();
        const size_t bytes_after_t1 = tqllm_cuda::fn_gdn_workspace_bytes();

        // Poison an equal-sized allocation on thread 1 to catch any premature free of thread 2's wbuf.
        DevBuf<float> d_poison(wbuf_floats);
        ck(cudaMemsetAsync(d_poison.p, 0x7F, wbuf_bytes, cudaStreamPerThread), "gdn poison memset");
        ck(cudaStreamSynchronize(cudaStreamPerThread), "gdn poison sync");

        {
            std::lock_guard<std::mutex> lk(iso_mu);
            t1_released = true;
        }
        iso_cv.notify_one();
        t2.join();
        tqllm_cuda::fn_gdn_set_kh(1);

        check(bytes_both >= bytes_t1 + wbuf_bytes, "gdn t2 allocated its own prefill wbuf");
        check(bytes_after_t1 + wbuf_bytes == bytes_both, "gdn t1 release frees only t1 wbuf");
        check(t2_ok, "gdn t2 WY launches stayed valid across t1 release");
        check(bytes_after_t2_second == bytes_after_t1, "gdn t2 reused its still-live wbuf without reallocation");
        const size_t bytes_after_t2 = tqllm_cuda::fn_gdn_workspace_bytes();
        const size_t decode_bytes = (size_t(3) << 19) * sizeof(float);
        check(bytes_after_t2 + wbuf_bytes + decode_bytes == bytes_after_t1,
              "gdn t2 exit frees t2 wbuf and decode workspace");
    }

    // Worker thread exit must free its per-thread decode slot, but pin a captured graph's buffer.
    {
        tqllm_cuda::fn_gdn_set_kh(1);
        tqllm_cuda::fn_gdn_release_workspaces();
        int cur = 0;
        ck(cudaGetDevice(&cur), "gdn thread-exit getDevice");
        const int dev = cur;
        DevBuf<float> cap_o(size_t(4) * VH * D), cap_s(size_t(VH) * D * D), ref_o_buf(size_t(4) * VH * D);
        tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, ref_o_buf.p,
                           KH, VH, D, 4, 1e-6f, nullptr, false, true);
        ck(cudaDeviceSynchronize(), "gdn cap ref sync");
        const auto ref_o = ref_o_buf.download(), ref_s = d_nx.download();
        cudaGraphExec_t exec = nullptr;
        size_t bytes_capture = 0;
        std::thread cap_thread([&] {
            if (cudaSetDevice(dev) != cudaSuccess) return;
            tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, cap_s.p, cap_o.p,
                               KH, VH, D, 4, 1e-6f, nullptr, false, true);
            if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return;
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return;
            tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, cap_s.p, cap_o.p,
                               KH, VH, D, 4, 1e-6f, nullptr, false, true);
            if (cudaStreamEndCapture(cudaStreamPerThread, &g) != cudaSuccess) return;
            if (tqllm::graph_exec_instantiate(&exec, g, 0) != cudaSuccess) {
                (void) cudaGraphDestroy(g);
                return;
            }
            (void) cudaGraphDestroy(g);
            bytes_capture = tqllm_cuda::fn_gdn_workspace_bytes();
        });
        cap_thread.join();
        check(exec != nullptr, "captured GDN graph created on worker thread");
        if (exec) {
            check(tqllm_cuda::fn_gdn_workspace_bytes() == bytes_capture,
                  "captured GDN workspace stays accounted after owner thread exit");
            constexpr size_t kDecodeFloats = size_t(3) << 19;
            DevBuf<float> poison(kDecodeFloats);
            ck(cudaMemsetAsync(poison.p, 0x7F, kDecodeFloats * sizeof(float), nullptr), "gdn poison memset");
            ck(cudaMemsetAsync(cap_o.p, 0, cap_o.n * sizeof(float), nullptr), "gdn cap clear out");
            ck(cudaMemsetAsync(cap_s.p, 0, cap_s.n * sizeof(float), nullptr), "gdn cap clear state");
            ck(cudaGraphLaunch(exec, nullptr), "gdn cap graph launch");
            ck(cudaStreamSynchronize(nullptr), "gdn cap graph sync");
            check(max_abs_diff(cap_o.download(), ref_o) == 0.0f &&
                      max_abs_diff(cap_s.download(), ref_s) == 0.0f,
                  "captured GDN graph output after owner thread exit");
            const auto hp = poison.download();
            float pbits = 0.0f;
            const uint32_t raw_p = 0x7F7F7F7Fu;
            std::memcpy(&pbits, &raw_p, sizeof(pbits));
            for (float v : hp) check(v == pbits, "captured GDN workspace was freed and reused");
            const size_t bytes_before_destroy = tqllm_cuda::fn_gdn_workspace_bytes();
            (void) tqllm::graph_exec_destroy(exec);
            check(tqllm_cuda::fn_gdn_workspace_bytes() + (size_t(3) << 19) * sizeof(float) == bytes_before_destroy,
                  "destroying the graph exec releases the captured GDN workspace");
        }
    }

    // Captured GDN buffers are released with their graph exec across repeating connection threads (no pin growth).
    {
        const size_t decode_bytes = (size_t(3) << 19) * sizeof(float);
        tqllm_cuda::fn_gdn_release_workspaces();
        const size_t before = tqllm_cuda::fn_gdn_workspace_bytes();
        int cur = 0;
        ck(cudaGetDevice(&cur), "gdn capture-cycle getDevice");
        const int dev = cur;
        for (int iter = 0; iter < 8; ++iter) {
            std::thread t([&] {
                if (cudaSetDevice(dev) != cudaSuccess) return;
                tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_out.p,
                                   KH, VH, D, 4, 1e-6f, nullptr, false, true);
                if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return;
                cudaGraph_t g = nullptr;
                cudaGraphExec_t e = nullptr;
                if (cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return;
                tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_out.p,
                                   KH, VH, D, 4, 1e-6f, nullptr, false, true);
                if (cudaStreamEndCapture(cudaStreamPerThread, &g) != cudaSuccess) return;
                if (tqllm::graph_exec_instantiate(&e, g, 0) == cudaSuccess) (void) tqllm::graph_exec_destroy(e);
                if (g) (void) cudaGraphDestroy(g);
                if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return;
            });
            t.join();
        }
        check(tqllm_cuda::fn_gdn_workspace_bytes() <= before + decode_bytes,
              "repeated connection threads must not accumulate pinned GDN workspaces");
    }

    // Reusing one exec via graph update across threads must replace (not accumulate) its captured GDN buffer.
    {
        const size_t decode_bytes = (size_t(3) << 19) * sizeof(float);
        tqllm_cuda::fn_gdn_release_workspaces();
        const size_t before = tqllm_cuda::fn_gdn_workspace_bytes();
        int cur = 0;
        ck(cudaGetDevice(&cur), "gdn update-cycle getDevice");
        const int dev = cur;
        cudaGraphExec_t shared = nullptr;
        for (int iter = 0; iter < 8; ++iter) {
            std::thread t([&] {
                if (cudaSetDevice(dev) != cudaSuccess) return;
                tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_out.p,
                                   KH, VH, D, 4, 1e-6f, nullptr, false, true);
                if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return;
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return;
                tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_out.p,
                                   KH, VH, D, 4, 1e-6f, nullptr, false, true);
                if (cudaStreamEndCapture(cudaStreamPerThread, &g) != cudaSuccess) return;
                bool updated = false;
                if (shared) {
                    cudaGraphExecUpdateResultInfo info{};
                    updated = tqllm::graph_exec_update(shared, g, &info) == cudaSuccess &&
                              info.result == cudaGraphExecUpdateSuccess;
                    if (!updated) {
                        (void) tqllm::graph_exec_destroy(shared);
                        shared = nullptr;
                    }
                }
                if (!updated && tqllm::graph_exec_instantiate(&shared, g, 0) != cudaSuccess) shared = nullptr;
                if (g) (void) cudaGraphDestroy(g);
                if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return;
            });
            t.join();
        }
        check(shared != nullptr, "shared GDN graph exec exists after update cycle");
        check(tqllm_cuda::fn_gdn_workspace_bytes() <= before + decode_bytes,
              "graph exec updates must replace rather than accumulate captured GDN workspaces");
        if (shared) (void) tqllm::graph_exec_destroy(shared);
    }

    // A stream that ran GDN releases its slot before destroy (accept streams of finished chats).
    {
        const size_t decode_bytes = (size_t(3) << 19) * sizeof(float);
        tqllm_cuda::fn_gdn_release_workspaces();
        const size_t before = tqllm_cuda::fn_gdn_workspace_bytes();
        for (int iter = 0; iter < 4; ++iter) {
            cudaStream_t own = nullptr;
            ck(cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking), "gdn own stream create");
            tqllm_cuda::fn_gdn(d_qkv.p, d_a.p, d_b.p, d_na.p, d_bi.p, d_st.p, d_nx.p, d_out.p,
                               KH, VH, D, 4, 1e-6f, own, false, true);
            ck(cudaStreamSynchronize(own), "gdn own stream sync");
            tqllm_cuda::fn_gdn_release_stream(own);
            ck(cudaStreamDestroy(own), "gdn own stream destroy");
        }
        check(tqllm_cuda::fn_gdn_workspace_bytes() <= before + decode_bytes,
              "finished accept streams must release their GDN workspaces");
    }

    tqllm_cuda::fn_gdn_release_workspaces();
    std::printf("ok: gdn (N=%d kh_err=%.4g, wy_err=%.4g, multi_bitexact=ok, fused=ok, streams=ok, tree=ok, release_iso=ok)\n",
                N, kh_oerr, wy_oerr);
}

// 5b. Dense attention dpos/tree clamped-workspace sentinel + fn_gemv_bf16_tokens pin==3 regression
void test_attn_dpos_tree_and_gemv() {
    // Workspace cap overrun regression: heads=16, kvheads in {2 (GQA-8), 4 (GQA-4)}, dim=256, n=7, max_pos=131072 -> block=3 < n=7
    // (3 batches [0..3), [3..6), [6..7), exercising both BN=2 at tok_off=3 and BN=1 at tok_off=6).
    const int H = 16, D = 256, N = 7, MAX_POS = 131072, ACTUAL_POS = 192;
    const int splits = (MAX_POS + N + 127) / 128;
    const size_t full_floats = size_t(N) * size_t(H) * size_t(splits) * size_t(D + 2);
    const size_t ws_floats = tqllm_cuda::fn_dense_attention_workspace(H, D, N, MAX_POS);
    check(ws_floats > 0 && ws_floats < full_floats, "fn_dense_attention_workspace must clamp below full N");

    const size_t kGuard = 4096;
    const float kSentinel = 12345.625f;
    DevBuf<float> d_ws(ws_floats + kGuard);
    std::vector<float> guard_init(kGuard, kSentinel);
    ck(cudaMemcpy(d_ws.p + ws_floats, guard_init.data(), kGuard * sizeof(float), cudaMemcpyHostToDevice), "ws guard H2D");

    const int kv_len = ACTUAL_POS + N;
    auto qf = rand_vec(size_t(N) * H * D, 551, 0.35f);
    DevBuf<float> d_q(qf.size()), d_out(qf.size());
    DevBuf<int> d_pos(1), d_par(N);
    std::vector<int> par(N);
    par[0] = -1;
    for (int i = 1; i < N; ++i) par[i] = i - 1;
    d_q.upload(qf); d_pos.upload({ACTUAL_POS}); d_par.upload(par);

    const float scale = 1.0f / std::sqrt(float(D));
    for (int KVH : {2, 4}) {
        auto kf = rand_vec(size_t(kv_len) * KVH * D, 552 + KVH, 0.35f);
        auto vf = rand_vec(size_t(kv_len) * KVH * D, 553 + KVH, 0.35f);
        std::vector<__nv_bfloat16> kb(kf.size()), vb(vf.size());
        for (size_t i = 0; i < kf.size(); ++i) kb[i] = f_to_bf16(kf[i]);
        for (size_t i = 0; i < vf.size(); ++i) vb[i] = f_to_bf16(vf[i]);
        DevBuf<__nv_bfloat16> d_k(kb.size()), d_v(vb.size());
        d_k.upload(kb); d_v.upload(vb);

        auto check_last_tok = [&](const std::vector<float> & got, const char * tag) {
            const int t = N - 1;  // Final token lives in batch 3 (b = 6), past batch 2 (b = 3)!
            const int lim = ACTUAL_POS + t + 1;
            float err = 0.0f;
            for (int h = 0; h < H; ++h) {
                const int kh = h / (H / KVH);
                std::vector<float> sc(lim);
                float mx = -INFINITY;
                for (int p = 0; p < lim; ++p) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d)
                        dot += qf[(size_t(t) * H + h) * D + d] * bf16_val(kb[(size_t(p) * KVH + kh) * D + d]);
                    sc[p] = dot * scale;
                    mx = std::max(mx, sc[p]);
                }
                float wsum = 0.0f;
                for (int p = 0; p < lim; ++p) { sc[p] = std::exp(sc[p] - mx); wsum += sc[p]; }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int p = 0; p < lim; ++p) acc += sc[p] * bf16_val(vb[(size_t(p) * KVH + kh) * D + d]);
                    accum_err(err, got[(size_t(t) * H + h) * D + d], acc / wsum, tag);
                }
            }
            check(err < 1e-2f, tag);
        };

        ck(cudaMemset(d_out.p, 0, qf.size() * sizeof(float)), "clear d_out before dpos");
        tqllm_cuda::fn_dense_attention_dpos(d_q.p, d_k.p, d_v.p, d_out.p, H, KVH, D, N, d_pos.p, MAX_POS, nullptr, d_ws.p);
        ck(cudaDeviceSynchronize(), "dpos clamped sync");
        check_last_tok(d_out.download(), "fn_dense_attention_dpos clamped batch 2");
        std::vector<float> guard_after(kGuard);
        ck(cudaMemcpy(guard_after.data(), d_ws.p + ws_floats, kGuard * sizeof(float), cudaMemcpyDeviceToHost), "ws guard D2H dpos");
        for (float g : guard_after) check(g == kSentinel, "fn_dense_attention_dpos overran clamped workspace");

        ck(cudaMemset(d_out.p, 0, qf.size() * sizeof(float)), "clear d_out before tree");
        tqllm_cuda::fn_dense_attention_tree(d_q.p, d_k.p, d_v.p, d_out.p, H, KVH, D, N, d_pos.p, d_par.p, MAX_POS, nullptr, d_ws.p);
        ck(cudaDeviceSynchronize(), "tree clamped sync");
        check_last_tok(d_out.download(), "fn_dense_attention_tree clamped batch 2");
        ck(cudaMemcpy(guard_after.data(), d_ws.p + ws_floats, kGuard * sizeof(float), cudaMemcpyDeviceToHost), "ws guard D2H tree");
        for (float g : guard_after) check(g == kSentinel, "fn_dense_attention_tree overran clamped workspace");
    }

    // fn_gemv_bf16_tokens with rows_per_block=3 (pin==3) and rows=64, tokens=9 must drop 0 rows.
    const int GR = 64, GC = 1024, GT = 9;
    auto hwf = rand_vec(size_t(GR) * GC, 560, 0.25f);
    auto hxf = rand_vec(size_t(GT) * GC, 561, 0.25f);
    std::vector<__nv_bfloat16> hwb(hwf.size());
    for (size_t i = 0; i < hwf.size(); ++i) hwb[i] = f_to_bf16(hwf[i]);
    DevBuf<__nv_bfloat16> d_gw(hwb.size());
    DevBuf<float> d_gx(hxf.size()), d_gy(size_t(GT) * GR);
    d_gw.upload(hwb); d_gx.upload(hxf);
    tqllm_cuda::fn_gemv_bf16_tokens(d_gw.p, d_gx.p, d_gy.p, GR, GC, GT, nullptr, 3);
    ck(cudaDeviceSynchronize(), "gemv rpb=3 sync");
    auto got_gy = d_gy.download();
    float gemv_err = 0.0f;
    for (int t = 0; t < GT; ++t) {
        for (int r = 0; r < GR; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < GC; ++c) acc += bf16_val(hwb[size_t(r) * GC + c]) * bf16_val(f_to_bf16(hxf[size_t(t) * GC + c]));
            accum_err(gemv_err, got_gy[size_t(t) * GR + r], acc, "fn_gemv_bf16_tokens pin=3");
        }
    }
    check(gemv_err < 2e-2f, "fn_gemv_bf16_tokens pin=3 parity");
    std::printf("ok: attn_dpos_tree_and_gemv (clamped_ws_guard=ok, gemv_pin3_err=%.4g)\n", gemv_err);
}

// 6. volta_prefill (G=8, G=12, G=4; causal & non-causal)
void test_volta_prefill() {
    auto run = [](int heads, int kvheads, int nq, int seq0, bool causal) {
        const int D = 256, G = heads / kvheads;
        const int klen = seq0 + nq - 1;
        auto qf = rand_vec(size_t(nq) * heads * D, 600 + heads + nq + (causal ? 1 : 0), 0.4f);
        auto kf = rand_vec(size_t(klen) * kvheads * D, 610 + heads, 0.4f);
        auto vf = rand_vec(size_t(klen) * kvheads * D, 620 + heads, 0.4f);
        std::vector<__nv_bfloat16> qb(qf.size()), kb(kf.size()), vb(vf.size());
        for (size_t i = 0; i < qf.size(); ++i) qb[i] = f_to_bf16(qf[i]);
        for (size_t i = 0; i < kf.size(); ++i) kb[i] = f_to_bf16(kf[i]);
        for (size_t i = 0; i < vf.size(); ++i) vb[i] = f_to_bf16(vf[i]);

        DevBuf<__nv_bfloat16> dq(qb.size()), dk(kb.size()), dv(vb.size()), dy(qb.size());
        DevBuf<int> dseq0(1);
        dq.upload(qb); dk.upload(kb); dv.upload(vb); dseq0.upload({seq0});
        const float scale = 1.0f / std::sqrt(float(D));
        tqllm_cuda::volta_prefill(dq.p, dk.p, dv.p, dy.p, dseq0.p, nq, heads, kvheads, scale, causal,
                                  tqllm_cuda::VoltaKv::bf16, nullptr);
        ck(cudaDeviceSynchronize(), "volta_prefill sync");
        auto got_b = dy.download();

        float max_e = 0.0f;
        for (int t = 0; t < nq; ++t) {
            const int lim = causal ? (seq0 + t) : klen;
            for (int h = 0; h < heads; ++h) {
                const int kh = h / G;
                std::vector<float> sc(lim);
                float mx = -INFINITY;
                for (int p = 0; p < lim; ++p) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += bf16_val(qb[(size_t(t) * heads + h) * D + d]) *
                               bf16_val(kb[(size_t(p) * kvheads + kh) * D + d]);
                    }
                    sc[p] = dot * scale;
                    mx = std::max(mx, sc[p]);
                }
                float wsum = 0.0f;
                for (int p = 0; p < lim; ++p) { sc[p] = std::exp(sc[p] - mx); wsum += sc[p]; }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int p = 0; p < lim; ++p) acc += sc[p] * bf16_val(vb[(size_t(p) * kvheads + kh) * D + d]);
                    const float ref = wsum > 0.0f ? acc / wsum : 0.0f;
                    const float got = bf16_val(got_b[(size_t(t) * heads + h) * D + d]);
                    accum_err(max_e, got, ref, "volta_prefill");
                }
            }
        }
        check(max_e < 1.5e-2f, "volta_prefill parity");
    };
    run(16, 2, 37, 15, true);
    run(24, 2, 19, 1, true);
    run(8, 2, 17, 10, false);
    std::printf("ok: volta_prefill (G=8, G=12, G=4 causal & bidir)\n");
}

// 7. MoE router, topk_slots, route_topk_slots, dedup, non-finite safety
void test_moe() {
    const int H = 128, E = 64, N = 8, K = 4;
    auto h_w = rand_vec(E * H, 701, 0.5f);
    auto h_ws = rand_vec(H, 703, 0.5f);
    auto h_x = rand_vec(N * H, 702, 0.5f);
    std::vector<int> h_slots(E);
    for (int e = 0; e < E; ++e) h_slots[e] = (e % 3 == 0) ? -1 : (e * 2);

    DevBuf<float> dw(h_w.size()), dws(H), dx(h_x.size()), dlog(N * (E + 1)), dlog2(E + 1);
    DevBuf<float> dwts(N * K), dwts2(K), dsw(N), dsw2(1);
    DevBuf<int> dslots(E), dids(N * K), drslots(N * K), dids2(K), drslots2(K);
    dw.upload(h_w); dws.upload(h_ws); dx.upload(h_x); dslots.upload(h_slots);

    tqllm_cuda::moe_router_f32(dw.p, dws.p, dx.p, dlog.p, H, E, N, nullptr);
    tqllm_cuda::moe_topk_slots(dlog.p, dslots.p, dids.p, drslots.p, dwts.p, dsw.p, E, K, N, 1.0f, 0, false, nullptr);
    tqllm_cuda::moe_route_topk_slots_f32(dw.p, dws.p, dx.p, dlog2.p, dslots.p, dids2.p, drslots2.p, dwts2.p, dsw2.p,
                                         E, H, K, 1.0f, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "moe sync");

    auto ids1 = dids.download(), slots1 = drslots.download();
    auto wts1 = dwts.download(), sw1 = dsw.download(), sw2 = dsw2.download();
    check(std::equal(ids1.begin(), ids1.begin() + K, dids2.download().begin()),
          "moe_route_topk_slots_f32 ids match split router+topk");
    check(std::equal(slots1.begin(), slots1.begin() + K, drslots2.download().begin()),
          "moe_route_topk_slots_f32 slots match split router+topk");
    check(max_abs_diff(std::vector<float>(wts1.begin(), wts1.begin() + K), dwts2.download()) < 1e-4f,
          "moe_route_topk_slots_f32 weights match");
    check(std::fabs(sw1[0] - sw2[0]) < 1e-4f, "moe_route_topk_slots_f32 shared weight match");

    // Dedup check
    DevBuf<int> ddmap(size_t(N * K) * tqllm_cuda::kDedupStride);
    check(tqllm_cuda::moe_topk_dedup(dlog.p, dids.p, dwts.p, dsw.p, E, K, N, 1.0f,
                                     dslots.p, drslots.p, ddmap.p, nullptr, N * K, nullptr),
          "moe_topk_dedup returned false");
    ck(cudaDeviceSynchronize(), "moe dedup sync");
    auto dmap = ddmap.download();
    int total_out = 0;
    for (int g = 0; g < N * K; ++g) {
        const int slot = dmap[g * tqllm_cuda::kDedupStride + 0];
        if (slot < 0) break;
        const int cnt = dmap[g * tqllm_cuda::kDedupStride + 1];
        check(cnt >= 1 && cnt <= tqllm_cuda::kDedupCols, "dedup count in range");
        total_out += cnt;
    }
    auto sl = drslots.download();
    int expected_res = 0;
    for (int s : sl) if (s >= 0) ++expected_res;
    check(total_out == expected_res, "moe_topk_dedup covers all resident assignments");
    {
        tqllm_cuda::moe_dedup_stats(nullptr);
        unsigned long long dstats[3] = {123ull, 456ull, 789ull};
        tqllm_cuda::moe_dedup_stats(dstats);
        ck(cudaGetLastError(), "moe_dedup_stats cudaMemcpyFromSymbol");
    }

    // Non-finite logits safety (all-NaN, all--Inf, mixed +Inf) and unaligned fallback across E=64 and E=128
    // (E=128 exercises route_topk_slots_256_f32_k warp-0 fast path; warp=false exercises block topk_k).
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float ninf = -std::numeric_limits<float>::infinity();
        const float pinf = std::numeric_limits<float>::infinity();
        for (int ee : {64, 128}) {
            const size_t ue = static_cast<size_t>(ee);
            std::vector<int> so(ue);
            for (int i = 0; i < ee; ++i) so[size_t(i)] = (i % 3 == 0) ? -1 : i * 2;
            std::vector<float> bad_log(size_t(3) * (ue + 1u), qnan);
            for (int i = 0; i < ee + 1; ++i) bad_log[ue + 1u + size_t(i)] = ninf;
            for (int i = 0; i < ee + 1; ++i) bad_log[size_t(2) * (ue + 1u) + size_t(i)] = float(i % 7) - 3.f;
            bad_log[size_t(2) * (ue + 1u) + 5u] = pinf;
            bad_log[size_t(2) * (ue + 1u) + 19u] = pinf;
            DevBuf<float> d_bad(bad_log.size()), d_bw(size_t(3 * K)), d_bsw(3);
            DevBuf<int> d_so(ue), d_bi(size_t(3 * K)), d_bs(size_t(3 * K));
            d_bad.upload(bad_log); d_so.upload(so);
            for (bool warp : {true, false}) {
                tqllm_cuda::moe_topk_variant(d_bad.p, d_bi.p, d_bw.p, d_bsw.p, ee, K, 3, 1.0f, warp, nullptr);
                ck(cudaDeviceSynchronize(), "moe_topk_variant non-finite sync");
                auto bi = d_bi.download();
                auto bw = d_bw.download();
                for (int i = 0; i < 3 * K; ++i) {
                    check(bi[i] >= 0 && bi[i] < ee, "moe_topk_variant non-finite id in bounds");
                    check(std::isfinite(bw[i]) && bw[i] >= 0.0f, "moe_topk_variant non-finite weight finite non-negative");
                }
            }
            tqllm_cuda::moe_topk_slots(d_bad.p, d_so.p, d_bi.p, d_bs.p, d_bw.p, d_bsw.p, ee, K, 3, 1.0f, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "moe_topk_slots non-finite sync");
            auto bi = d_bi.download();
            auto bs = d_bs.download();
            auto bw = d_bw.download();
            for (int i = 0; i < 3 * K; ++i) {
                check(bi[i] >= 0 && bi[i] < ee && bs[i] == so[size_t(bi[i])], "moe_topk_slots non-finite id/slot");
                check(std::isfinite(bw[i]) && bw[i] >= 0.0f, "moe_topk_slots non-finite weight");
            }
            auto wg = rand_vec(ee * H, 710 + ee, 0.4f);
            auto xp = rand_vec(H + 4, 711 + ee, 0.4f);
            DevBuf<float> dwg(wg.size()), dxp(xp.size()), dl_a(ee + 1), dl_b(ee + 1), dw_a(K), dw_b(K), dsw_a(1), dsw_b(1);
            DevBuf<int> di_a(K), di_b(K), ds_a(K), ds_b(K);
            dwg.upload(wg); dxp.upload(xp);
            // Unaligned x = dxp.p + 1 takes fallback; must match split moe_router_f32 + moe_topk_slots.
            tqllm_cuda::moe_router_f32(dwg.p, dws.p, dxp.p + 1, dl_a.p, H, ee, 1, nullptr);
            tqllm_cuda::moe_topk_slots(dl_a.p, d_so.p, di_a.p, ds_a.p, dw_a.p, dsw_a.p, ee, K, 1, 1.0f, 0, false, nullptr);
            tqllm_cuda::moe_route_topk_slots_f32(dwg.p, dws.p, dxp.p + 1, dl_b.p, d_so.p, di_b.p, ds_b.p, dw_b.p, dsw_b.p,
                                                 ee, H, K, 1.0f, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "moe_route_topk_slots_f32 unaligned fallback sync");
            check(di_a.download() == di_b.download() && ds_a.download() == ds_b.download(),
                  "moe_route_topk_slots_f32 unaligned fallback parity");
            // Aligned NaN input hits route_topk_slots_256_f32_k directly (including E=128 warp-0 fast path).
            std::vector<float> nan_x(H, qnan);
            DevBuf<float> d_nx(H);
            d_nx.upload(nan_x);
            tqllm_cuda::moe_route_topk_slots_f32(dwg.p, dws.p, d_nx.p, dl_b.p, d_so.p, di_b.p, ds_b.p, dw_b.p, dsw_b.p,
                                                 ee, H, K, 1.0f, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "moe_route_topk_slots_f32 non-finite sync");
            auto bi2 = di_b.download(), bs2 = ds_b.download();
            auto bw2 = dw_b.download();
            for (int i = 0; i < K; ++i) {
                check(bi2[i] >= 0 && bi2[i] < ee && bs2[i] == so[size_t(bi2[i])],
                      "moe_route_topk_slots_f32 non-finite id/slot in bounds");
                check(std::isfinite(bw2[i]) && bw2[i] >= 0.0f,
                      "moe_route_topk_slots_f32 non-finite weight finite non-negative");
            }
        }
    }

    // logits_filter_exp with n = 40 > 32 (exercises logits_filter_init_k stride loop) eagerly + under HIP graph replay.
    {
        constexpr int V2 = 1024, N2 = 40, kMax2 = 128;
        constexpr float temp2 = 0.7f, min_p2 = 1e-4f;
        const float delta2 = std::log(min_p2) * temp2;
        std::vector<float> hl2(size_t(N2) * V2);
        std::vector<int> exp_cnt2(N2, 0);
        for (int r = 0; r < N2; ++r) {
            float * row = hl2.data() + size_t(r) * V2;
            for (int v = 0; v < V2; ++v) row[v] = -25.f + 0.01f * float((v * 13 + r * 7) % 100);
            const int peak = (r * 23 + 11) % V2;
            row[peak] = 4.0f + 0.05f * float(r);
            row[(peak + 17) % V2] = row[peak] - 1.5f;
            float mx = row[0];
            for (int v = 1; v < V2; ++v) mx = std::max(mx, row[v]);
            const float cut = mx + delta2;
            for (int v = 0; v < V2; ++v) if (row[v] > cut) ++exp_cnt2[r];
        }
        DevBuf<float> dl2(hl2.size()), dp2(size_t(N2) * kMax2);
        DevBuf<int> drm2(N2), did2(size_t(N2) * kMax2), dc2(N2);
        dl2.upload(hl2);
        cudaStream_t st = nullptr;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "logits_filter_exp stream");
        tqllm_cuda::logits_filter_exp(dl2.p, V2, N2, temp2, min_p2, drm2.p, dp2.p, did2.p, dc2.p, kMax2, st);
        ck(cudaStreamSynchronize(st), "logits_filter_exp eager sync");
        check(dc2.download() == exp_cnt2, "logits_filter_exp n=40 eager counts");

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "logits_filter_exp capture begin");
        tqllm_cuda::logits_filter_exp(dl2.p, V2, N2, temp2, min_p2, drm2.p, dp2.p, did2.p, dc2.p, kMax2, st);
        ck(cudaStreamEndCapture(st, &gr), "logits_filter_exp capture end");
        ck(cudaGraphInstantiate(&ge, gr, 0), "logits_filter_exp instantiate");
        ck(cudaGraphDestroy(gr), "logits_filter_exp destroy graph");
        ck(cudaMemsetAsync(dc2.p, 0x7f, size_t(N2) * sizeof(int), st), "logits_filter_exp poison");
        ck(cudaGraphLaunch(ge, st), "logits_filter_exp replay");
        ck(cudaStreamSynchronize(st), "logits_filter_exp replay sync");
        check(dc2.download() == exp_cnt2, "logits_filter_exp n=40 graph replay counts");
        (void) cudaGraphExecDestroy(ge);
        (void) cudaStreamDestroy(st);
    }

    check(moe_topk_parity_test::run_moe_topk_warp_parity_tests("flashnext-hip"), "moe topk warp/dedup parity");
    std::printf("ok: moe (router + route_topk_slots + dedup + non-finite + logits_filter)\n");
}

// 8. DFlash2 + attention_gen + topk16_big + argmax_cols
void test_dflash_and_attn_gen() {
    // argmax_cols & topk16_big
    const int R = 4, L = 12345;
    auto scores = rand_vec(size_t(R) * L, 801, 10.0f);
    DevBuf<float> dsc(scores.size()), dtv(R * 16);
    DevBuf<uint32_t> damax(R), dti(R * 16);
    DevBuf<uint8_t> dscratch(size_t(R) * 64 * 16 * 8 + size_t(R) * 128 * 8);
    dsc.upload(scores);
    tqllm_cuda::argmax_cols(dsc.p, L, R, damax.p, dscratch.p, nullptr);
    tqllm_cuda::topk16_big(dsc.p, L, R, dtv.p, dti.p, dscratch.p, nullptr);
    ck(cudaDeviceSynchronize(), "argmax/topk16_big sync");
    auto got_amax = damax.download();
    auto got_tv = dtv.download();
    auto got_ti = dti.download();
    for (int r = 0; r < R; ++r) {
        std::vector<std::pair<float, uint32_t>> pairs(L);
        for (int i = 0; i < L; ++i) pairs[i] = {scores[size_t(r) * L + i], uint32_t(i)};
        std::partial_sort(pairs.begin(), pairs.begin() + 16, pairs.end(), [](auto a, auto b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        check(got_amax[r] == pairs[0].second, "argmax_cols parity");
        for (int k = 0; k < 16; ++k) {
            check(got_ti[r * 16 + k] == pairs[k].second && got_tv[r * 16 + k] == pairs[k].first,
                  "topk16_big parity");
        }
    }

    // topk16_big +INFINITY round-0 regression on multi-chunk length (> 256 * 16 * 64 = 262144)
    {
        const int BL = 262281;
        std::vector<float> bsc(BL, -1.0f);
        bsc[0] = std::numeric_limits<float>::infinity();
        bsc[100000] = std::numeric_limits<float>::infinity();
        bsc[262200] = 42.0f;
        DevBuf<float> dbsc(BL), dbtv(16);
        DevBuf<uint32_t> dbti(16);
        DevBuf<uint8_t> dbscratch(size_t(64) * 16 * 8 + size_t(128) * 8);
        dbsc.upload(bsc);
        tqllm_cuda::topk16_big(dbsc.p, BL, 1, dbtv.p, dbti.p, dbscratch.p, nullptr);
        ck(cudaDeviceSynchronize(), "topk16_big +INF sync");
        auto tv = dbtv.download();
        auto ti = dbti.download();
        check(ti[0] == 0u && std::isinf(tv[0]) && tv[0] > 0.0f, "topk16_big +INF slot 0");
        check(ti[1] == 100000u && std::isinf(tv[1]) && tv[1] > 0.0f, "topk16_big +INF slot 1");
        check(ti[2] == 262200u && tv[2] == 42.0f, "topk16_big +INF slot 2");
    }

    // dflash_rms in-place (x == y) vs out-of-place for both len=128 and len=256
    for (int rlen : {128, 256}) {
        const int RN = 4, RROWS = 3;
        auto rx = rand_vec(size_t(RN) * RROWS * rlen, 815 + rlen, 0.5f);
        auto rw = rand_vec(rlen, 816 + rlen, 0.5f);
        std::vector<__nv_bfloat16> rxb(rx.size());
        for (size_t i = 0; i < rx.size(); ++i) rxb[i] = f_to_bf16(rx[i]);
        DevBuf<__nv_bfloat16> d_rx(rxb.size()), d_roop(rxb.size()), d_rip(rxb.size());
        DevBuf<float> d_rw(rlen);
        d_rx.upload(rxb); d_rip.upload(rxb); d_rw.upload(rw);
        tqllm_cuda::dflash_rms(d_rx.p, RROWS * rlen, rlen, d_rw.p, d_roop.p, RROWS * rlen, rlen, rlen, RROWS, RN, 1e-6f, nullptr);
        tqllm_cuda::dflash_rms(d_rip.p, RROWS * rlen, rlen, d_rw.p, d_rip.p, RROWS * rlen, rlen, rlen, RROWS, RN, 1e-6f, nullptr);
        ck(cudaDeviceSynchronize(), "dflash_rms sync");
        auto oop = d_roop.download(), ip = d_rip.download();
        check(std::memcmp(oop.data(), ip.data(), oop.size() * sizeof(__nv_bfloat16)) == 0,
              "dflash_rms in-place vs out-of-place bit-exact");
        float rerr = 0.0f;
        for (int i = 0; i < RN * RROWS; ++i) {
            float ss = 0.0f;
            for (int j = 0; j < rlen; ++j) {
                const float v = bf16_val(rxb[size_t(i) * rlen + j]);
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss / float(rlen) + 1e-6f);
            for (int j = 0; j < rlen; ++j) {
                const float ref = bf16_val(rxb[size_t(i) * rlen + j]) * inv * rw[j];
                accum_err(rerr, bf16_val(oop[size_t(i) * rlen + j]), ref, "dflash_rms");
            }
        }
        check(rerr < 2e-2f, "dflash_rms parity");
    }

    // dflash_lattice with non-multiple-of-32 rank = 48
    {
        const int LN = 4, RANK = 48, VOCAB = 32;
        std::vector<uint32_t> cand(LN * 16);
        for (int i = 0; i < LN * 16; ++i) cand[i] = uint32_t((i * 7 + 3) % VOCAB);
        auto unary = rand_vec(LN * 16, 821, 1.0f);
        auto gatef = rand_vec(LN * RANK, 822, 0.5f);
        auto nextf = rand_vec(VOCAB * RANK, 823, 0.4f);
        auto prevf = rand_vec(VOCAB * RANK, 824, 0.4f);
        std::vector<__nv_bfloat16> gateb(gatef.size()), nextb(nextf.size()), prevb(prevf.size());
        for (size_t i = 0; i < gatef.size(); ++i) gateb[i] = f_to_bf16(gatef[i]);
        for (size_t i = 0; i < nextf.size(); ++i) nextb[i] = f_to_bf16(nextf[i]);
        for (size_t i = 0; i < prevf.size(); ++i) prevb[i] = f_to_bf16(prevf[i]);
        DevBuf<uint32_t> d_cand(cand.size());
        DevBuf<float> d_unary(unary.size()), d_score(LN * 256);
        DevBuf<__nv_bfloat16> d_gate(gateb.size()), d_next(nextb.size()), d_prev(prevb.size());
        d_cand.upload(cand); d_unary.upload(unary); d_gate.upload(gateb); d_next.upload(nextb); d_prev.upload(prevb);
        const uint32_t anchor = 5u;
        tqllm_cuda::dflash_lattice(d_cand.p, d_unary.p, d_gate.p, RANK,
                                   tqllm_cuda::SelTable{d_next.p, false}, tqllm_cuda::SelTable{d_prev.p, false},
                                   anchor, LN, RANK, d_score.p, nullptr);
        ck(cudaDeviceSynchronize(), "dflash_lattice rank=48 sync");
        auto got_sc = d_score.download();
        float lerr = 0.0f;
        for (int i = 1; i < LN; ++i) {
            const int jlim = (i == 1) ? 1 : 16;
            for (int j = 0; j < jlim; ++j) {
                const uint32_t pid = (i == 1) ? anchor : cand[(i - 1) * 16 + j];
                for (int k = 0; k < 16; ++k) {
                    const uint32_t cid = cand[i * 16 + k];
                    float dot = 0.0f;
                    for (int r = 0; r < RANK; ++r) {
                        dot += bf16_val(nextb[cid * RANK + r]) * bf16_val(prevb[pid * RANK + r]) * bf16_val(gateb[i * RANK + r]);
                    }
                    accum_err(lerr, got_sc[(i * 16 + j) * 16 + k], unary[i * 16 + k] + dot, "dflash_lattice rank=48");
                }
            }
        }
        check(lerr < 1e-3f, "dflash_lattice rank=48 parity");
    }

    // dflash_chain_coupled non-finite / all-below-cut safety (must not OOB)
    {
        const int WANT = 3;
        std::vector<uint32_t> cidx((WANT + 1) * 16);
        for (size_t i = 0; i < cidx.size(); ++i) cidx[i] = uint32_t(100u + i);
        std::vector<float> nan_sc((WANT + 1) * 256, std::numeric_limits<float>::quiet_NaN());
        DevBuf<uint32_t> d_cidx(cidx.size()), d_ctok(WANT);
        DevBuf<float> d_csc(nan_sc.size());
        d_cidx.upload(cidx); d_csc.upload(nan_sc);
        d_ctok.upload(std::vector<uint32_t>(WANT, 0xffffffffu));
        tqllm_cuda::dflash_chain_coupled(d_cidx.p, d_csc.p, WANT, d_ctok.p, 42ull, 0u, 1.0f, -10.0f, nullptr);
        ck(cudaDeviceSynchronize(), "dflash_chain_coupled NaN sync");
        auto got_tok = d_ctok.download();
        for (int i = 0; i < WANT; ++i) {
            check(got_tok[i] == cidx[(i + 1) * 16], "dflash_chain_coupled all-NaN fallback picks valid cand 0");
        }
        std::vector<float> fin_sc((WANT + 1) * 256, 0.0f);
        d_csc.upload(fin_sc);
        d_ctok.upload(std::vector<uint32_t>(WANT, 0xffffffffu));
        tqllm_cuda::dflash_chain_coupled(d_cidx.p, d_csc.p, WANT, d_ctok.p, 42ull, 0u, 1.0f, +1.0f, nullptr);
        ck(cudaDeviceSynchronize(), "dflash_chain_coupled all-cut sync");
        got_tok = d_ctok.download();
        for (int i = 0; i < WANT; ++i) {
            check(got_tok[i] == cidx[(i + 1) * 16], "dflash_chain_coupled all-cut fallback picks valid cand 0");
        }
    }

    // dflash_conv
    const int N = 8, C = 128, GRP = 16, G = C / GRP, SIDE = 1, DYN_S = 4 * G;
    auto hf = rand_vec(N * C, 802, 0.5f);
    auto dynf = rand_vec(N * DYN_S, 803, 0.5f);
    auto basef = rand_vec(4 * C, 804, 0.5f);
    std::vector<__nv_bfloat16> hb(hf.size()), dynb(dynf.size());
    for (size_t i = 0; i < hf.size(); ++i) hb[i] = f_to_bf16(hf[i]);
    for (size_t i = 0; i < dynf.size(); ++i) dynb[i] = f_to_bf16(dynf[i]);
    DevBuf<__nv_bfloat16> dh(hb.size()), ddyn(dynb.size()), dy(hb.size());
    DevBuf<float> dbase(basef.size());
    dh.upload(hb); ddyn.upload(dynb); dbase.upload(basef);
    tqllm_cuda::dflash_conv(dh.p, ddyn.p, DYN_S, dbase.p, SIDE, dy.p, N, C, GRP, nullptr, 0);
    ck(cudaDeviceSynchronize(), "dflash_conv sync");
    auto got_conv = dy.download();
    float conv_err = 0.0f;
    for (int t = 0; t < N; ++t) {
        for (int c = 0; c < C; ++c) {
            const int g = c / GRP;
            float acc = 0.0f;
            for (int tap = 0; tap < 2; ++tap) {
                const int src_t = t - tap;
                if (src_t < 0) continue;
                const float w = bf16_val(dynb[t * DYN_S + g + G * (tap + 2 * SIDE)]) +
                                basef[c + C * (tap + 2 * SIDE)];
                acc += w * bf16_val(hb[src_t * C + c]);
            }
            accum_err(conv_err, bf16_val(got_conv[t * C + c]), acc, "dflash_conv");
        }
    }
    check(conv_err < 2e-2f, "dflash_conv parity");

    // CPU reference helper for non-causal block attention_gen128 (supports optional sliding window and ring buffer).
    auto cpu_attn_gen_ref = [&](const __nv_bfloat16 * q_seq, const __nv_bfloat16 * k_seq, const __nv_bfloat16 * v_seq,
                                const __nv_bfloat16 * got_seq, int H, int KVH, int POS, int NQ, int WIN, int RING,
                                float scale, const char * tag) {
        const int D = 128;
        float err = 0.0f;
        for (int z = 0; z < NQ; ++z) {
            const int p = POS + z;
            const int lo = (WIN > 0) ? std::max(0, p - WIN + 1) : 0;
            const int hi = POS + NQ;
            for (int h = 0; h < H; ++h) {
                const int kh = h / (H / KVH);
                std::vector<float> sc(size_t(hi - lo));
                float mx = -INFINITY;
                for (int k = lo; k < hi; ++k) {
                    const int slot = (RING > 0) ? (k % RING) : k;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d)
                        dot += bf16_val(q_seq[(size_t(z) * H + h) * D + d]) * bf16_val(k_seq[(size_t(slot) * KVH + kh) * D + d]);
                    sc[size_t(k - lo)] = dot * scale;
                    mx = std::max(mx, sc[size_t(k - lo)]);
                }
                float wsum = 0.0f;
                for (float & s : sc) { s = std::exp(s - mx); wsum += s; }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int k = lo; k < hi; ++k) {
                        const int slot = (RING > 0) ? (k % RING) : k;
                        acc += sc[size_t(k - lo)] * bf16_val(v_seq[(size_t(slot) * KVH + kh) * D + d]);
                    }
                    accum_err(err, bf16_val(got_seq[(size_t(z) * H + h) * D + d]), acc / wsum, tag);
                }
            }
        }
        return err;
    };

    // attention_gen128 (non-causal DFlash block + sliding window + ring wrap + BM=32/64 + multi + graph)
    auto verify_ag_single = [&](int H, int KVH, int POS, int NQ, int MAX_SEQ, int WIN, int RING, int seed) {
        const int D = 128;
        const int kv_slots = (RING > 0) ? RING : std::max(MAX_SEQ, POS + NQ);
        auto qf = rand_vec(size_t(NQ) * H * D, seed, 0.4f);
        auto kf = rand_vec(size_t(kv_slots) * KVH * D, seed + 1, 0.4f);
        auto vf = rand_vec(size_t(kv_slots) * KVH * D, seed + 2, 0.4f);
        std::vector<__nv_bfloat16> qb(qf.size()), kb(kf.size()), vb(vf.size());
        for (size_t i = 0; i < qf.size(); ++i) qb[i] = f_to_bf16(qf[i]);
        for (size_t i = 0; i < kf.size(); ++i) kb[i] = f_to_bf16(kf[i]);
        for (size_t i = 0; i < vf.size(); ++i) vb[i] = f_to_bf16(vf[i]);
        const int pfloats = tqllm_cuda::attention_gen_partial_floats(H, std::max(MAX_SEQ, RING > 0 ? RING : MAX_SEQ), NQ);
        DevBuf<__nv_bfloat16> dq(qb.size()), dk(kb.size()), dv(vb.size()), dyo(qb.size());
        DevBuf<float> dpart(pfloats);
        DevBuf<int> dpos(1);
        dq.upload(qb); dk.upload(kb); dv.upload(vb); dpos.upload({POS});
        const float scale = 1.0f / std::sqrt(float(D));
        tqllm_cuda::attention_gen128(dq.p, dk.p, dv.p, dyo.p, dpart.p, dpos.p, NQ, MAX_SEQ, H, KVH, scale, false, WIN, nullptr, RING);
        ck(cudaDeviceSynchronize(), "attention_gen128 sync");
        auto got_ag = dyo.download();
        const float err = cpu_attn_gen_ref(qb.data(), kb.data(), vb.data(), got_ag.data(), H, KVH, POS, NQ, WIN, RING, scale, "attention_gen128");
        check(err < 2e-2f, "attention_gen128 WMMA parity");
        return err;
    };
    float ag_err = 0.0f;
    ag_err = std::max(ag_err, verify_ag_single(16, 4, 32, 8, 64, 24, 0, 805));      // BM=32 exact (total_q=32, DFlash2 shape)
    ag_err = std::max(ag_err, verify_ag_single(12, 4, 170, 7, 256, 40, 0, 830));    // BM=32 partial (total_q=21) + window boundary
    ag_err = std::max(ag_err, verify_ag_single(16, 2, 170, 8, 256, 40, 0, 835));    // BM=64 exact (total_q=64) + window boundary
    ag_err = std::max(ag_err, verify_ag_single(16, 1, 125, 5, 192, 48, 128, 840));  // BM=64 multi-block (total_q=80) + true 127->0 ring wrap
    ag_err = std::max(ag_err, verify_ag_single(16, 4, 252, 8, 512, 48, 128, 845));  // BM=32 + true 255->0 ring wrap past ring size

    // attention_gen128_multi (S=3, distinct dpos, sliding window + ring wrap) + HIP graph capture/replay + unaligned fallback
    {
        const int H = 16, KVH = 4, D = 128, NQ = 8, MAX_SEQ = 256, WIN = 48, RING = 128, S = 3;
        const int q_stride = NQ * H * D;
        const int p_stride = tqllm_cuda::attention_gen_partial_floats(H, MAX_SEQ, NQ);
        const std::vector<int> h_dpos = {15, 122, 252};
        auto qf = rand_vec(size_t(S) * q_stride, 850, 0.4f);
        std::vector<__nv_bfloat16> qb(qf.size());
        for (size_t i = 0; i < qf.size(); ++i) qb[i] = f_to_bf16(qf[i]);
        std::vector<std::vector<__nv_bfloat16>> k_host(S), v_host(S);
        std::deque<DevBuf<__nv_bfloat16>> dk_s, dv_s;
        std::vector<const __nv_bfloat16 *> h_kp(S), h_vp(S);
        for (int s = 0; s < S; ++s) {
            auto kf = rand_vec(size_t(RING) * KVH * D, 851 + s * 2, 0.4f);
            auto vf = rand_vec(size_t(RING) * KVH * D, 852 + s * 2, 0.4f);
            k_host[s].resize(kf.size()); v_host[s].resize(vf.size());
            for (size_t i = 0; i < kf.size(); ++i) { k_host[s][i] = f_to_bf16(kf[i]); v_host[s][i] = f_to_bf16(vf[i]); }
            dk_s.emplace_back(k_host[s].size());
            dv_s.emplace_back(v_host[s].size());
            dk_s.back().upload(k_host[s]);
            dv_s.back().upload(v_host[s]);
            h_kp[s] = dk_s.back().p;
            h_vp[s] = dv_s.back().p;
        }
        DevBuf<__nv_bfloat16> dq(qb.size()), dyo(qb.size());
        DevBuf<float> dpart(size_t(S) * p_stride);
        DevBuf<int> dpos(S);
        DevBuf<const __nv_bfloat16 *> dkp(S), dvp(S);
        dq.upload(qb); dpos.upload(h_dpos); dkp.upload(h_kp); dvp.upload(h_vp);
        const float scale = 1.0f / std::sqrt(float(D));
        // Verify TC path activates on aligned inputs and falls back cleanly (returns 0) on unaligned q.
        check(tqllm_cuda::attention_gen128_noncausal_tc(dq.p, dk_s[0].p, dv_s[0].p, dpart.p, dpos.p, NQ, H, KVH, 4,
                                                        scale, WIN, RING, nullptr) > 0,
              "attention_gen128_noncausal_tc active on aligned inputs");
        check(tqllm_cuda::attention_gen128_noncausal_tc(dq.p + 1, dk_s[0].p, dv_s[0].p, dpart.p, dpos.p, NQ, H, KVH, 4,
                                                        scale, WIN, RING, nullptr) == 0,
              "attention_gen128_noncausal_tc returns 0 on unaligned inputs");
        ck(cudaStreamSynchronize(cudaStreamPerThread), "ag TC probe sync");

        // Capture & replay multi-seq WMMA attention in a HIP graph with mutated dpos (verify BOTH replays).
        cudaStream_t cap_s = nullptr;
        ck(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking), "ag cap stream");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal), "ag begin capture");
        tqllm_cuda::attention_gen128_multi(dq.p, dkp.p, dvp.p, dyo.p, dpart.p, q_stride, p_stride,
                                           dpos.p, NQ, MAX_SEQ, H, KVH, scale, false, WIN, S, cap_s, RING);
        ck(cudaStreamEndCapture(cap_s, &g), "ag end capture");
        ck(cudaGraphInstantiate(&ge, g, 0), "ag instantiate");
        ck(cudaGraphLaunch(ge, cap_s), "ag launch 1");
        ck(cudaStreamSynchronize(cap_s), "ag sync 1");
        const auto got_m1 = dyo.download();
        for (int s = 0; s < S; ++s) {
            ag_err = std::max(ag_err, cpu_attn_gen_ref(qb.data() + size_t(s) * q_stride, k_host[s].data(), v_host[s].data(),
                                                       got_m1.data() + size_t(s) * q_stride, H, KVH, h_dpos[s], NQ, WIN, RING,
                                                       scale, "attention_gen128_multi replay 1"));
        }
        const std::vector<int> h_dpos2 = {195, 25, 124};
        dpos.upload(h_dpos2);
        ck(cudaGraphLaunch(ge, cap_s), "ag launch 2");
        ck(cudaStreamSynchronize(cap_s), "ag sync 2");
        ck(cudaGraphExecDestroy(ge), "ag exec destroy");
        ck(cudaGraphDestroy(g), "ag graph destroy");
        ck(cudaStreamDestroy(cap_s), "ag stream destroy");

        const auto got_m2 = dyo.download();
        for (int s = 0; s < S; ++s) {
            ag_err = std::max(ag_err, cpu_attn_gen_ref(qb.data() + size_t(s) * q_stride, k_host[s].data(), v_host[s].data(),
                                                       got_m2.data() + size_t(s) * q_stride, H, KVH, h_dpos2[s], NQ, WIN, RING,
                                                       scale, "attention_gen128_multi replay 2"));
        }
        check(ag_err < 2e-2f, "attention_gen128_multi graph WMMA parity");
    }

    // Batch-invariance: long-window single-seq vs multi-seq (S=4) must use identical splits and match bit-for-bit.
    {
        const int H = 16, KVH = 4, D = 128, NQ = 8, MAX_SEQ = 1216, WIN = 1024, RING = 1216, POS = 1016, S = 4;
        const int q_stride = NQ * H * D;
        const int p_stride = tqllm_cuda::attention_gen_partial_floats(H, MAX_SEQ, NQ);
        auto qf = rand_vec(size_t(q_stride), 870, 0.3f);
        auto kf = rand_vec(size_t(RING) * KVH * D, 871, 0.3f);
        auto vf = rand_vec(size_t(RING) * KVH * D, 872, 0.3f);
        // Plant two large near-equal competing keys at 0 and 512 so different split counts alter merge order.
        for (int d = 0; d < D; ++d) {
            qf[d] = 1.0f;
            kf[(size_t(0) * KVH + 0) * D + d] = 1.0f;
            kf[(size_t(512) * KVH + 0) * D + d] = 1.0f;
            vf[(size_t(0) * KVH + 0) * D + d] = 10.0f;
            vf[(size_t(512) * KVH + 0) * D + d] = -10.0f;
        }
        std::vector<__nv_bfloat16> qb1(q_stride), kb(kf.size()), vb(vf.size());
        for (int i = 0; i < q_stride; ++i) qb1[i] = f_to_bf16(qf[i]);
        for (size_t i = 0; i < kf.size(); ++i) kb[i] = f_to_bf16(kf[i]);
        for (size_t i = 0; i < vf.size(); ++i) vb[i] = f_to_bf16(vf[i]);
        std::vector<__nv_bfloat16> qb_m(size_t(S) * q_stride);
        for (int s = 0; s < S; ++s) std::copy(qb1.begin(), qb1.end(), qb_m.begin() + size_t(s) * q_stride);
        DevBuf<__nv_bfloat16> dq1(q_stride), dqm(qb_m.size()), dk(kb.size()), dv(vb.size()), dy1(q_stride), dym(qb_m.size());
        DevBuf<float> dp1(p_stride), dpm(size_t(S) * p_stride);
        DevBuf<int> dpos1(1), dposm(S);
        DevBuf<const __nv_bfloat16 *> dkp(S), dvp(S);
        dq1.upload(qb1); dqm.upload(qb_m); dk.upload(kb); dv.upload(vb);
        dpos1.upload({POS}); dposm.upload(std::vector<int>(S, POS));
        dkp.upload(std::vector<const __nv_bfloat16 *>(S, dk.p));
        dvp.upload(std::vector<const __nv_bfloat16 *>(S, dv.p));
        const float scale = 1.0f / std::sqrt(float(D));
        tqllm_cuda::attention_gen128(dq1.p, dk.p, dv.p, dy1.p, dp1.p, dpos1.p, NQ, MAX_SEQ, H, KVH, scale, false, WIN, nullptr, RING);
        tqllm_cuda::attention_gen128_multi(dqm.p, dkp.p, dvp.p, dym.p, dpm.p, q_stride, p_stride,
                                           dposm.p, NQ, MAX_SEQ, H, KVH, scale, false, WIN, S, nullptr, RING);
        ck(cudaDeviceSynchronize(), "attention_gen128 batch-invariance sync");
        const auto y1 = dy1.download(), ym = dym.download();
        for (int s = 0; s < S; ++s) {
            check(std::memcmp(y1.data(), ym.data() + size_t(s) * q_stride, size_t(q_stride) * sizeof(__nv_bfloat16)) == 0,
                  "attention_gen128 single-vs-multi bit-exact batch invariance");
        }
    }

    // dflash_tp_stage_bfp10 + dflash_tp_sum_bfp10 roundtrip
    const int TPN = 256;
    auto a_f = rand_vec(TPN, 808, 1.0f);
    auto b_f = rand_vec(TPN, 809, 1.0f);
    std::vector<__nv_bfloat16> a_b(TPN), b_b(TPN);
    for (int i = 0; i < TPN; ++i) { a_b[i] = f_to_bf16(a_f[i]); b_b[i] = f_to_bf16(b_f[i]); }
    DevBuf<__nv_bfloat16> da(TPN), db(TPN), dpk(TPN), dr(TPN);
    da.upload(a_b); db.upload(b_b);
    tqllm_cuda::dflash_tp_stage_bfp10(db.p, dpk.p, TPN, nullptr);
    tqllm_cuda::dflash_tp_sum_bfp10(da.p, dpk.p, dr.p, TPN, false, true, nullptr);
    ck(cudaDeviceSynchronize(), "dflash_tp_bfp10 sync");
    auto got_tp = dr.download();
    float tp_err = 0.0f;
    for (int i = 0; i < TPN; ++i) {
        const float ref = bf16_val(a_b[i]) + bf16_val(b_b[i]);
        accum_err(tp_err, bf16_val(got_tp[i]), ref, "dflash_tp_bfp10");
    }
    check(tp_err < 3e-2f, "dflash_tp_bfp10 roundtrip parity");

    std::printf("ok: dflash_and_attn_gen (conv=%.4g, attn_gen=%.4g, tp_bfp10=%.4g, rms/lattice/inf/nan=ok)\n",
                conv_err, ag_err, tp_err);
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no HIP GPU available\n");
        return 77;
    }
    if (!tqllm::has_bf16()) {
        std::printf("SKIP: GPU lacks native BF16 support\n");
        return 77;
    }
    test_engine_registration();
    test_shims();
    test_q8e_fused();
    test_hc_and_fp8();
    test_gdn();
    test_attn_dpos_tree_and_gemv();
    test_volta_prefill();
    test_moe();
    test_dflash_and_attn_gen();
    std::printf("ALL flashnext_hip TESTS PASSED\n");
    return 0;
}
