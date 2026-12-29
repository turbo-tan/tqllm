// AMD ROCm/HIP device & runtime foundation smoke test (runs on wave32 RDNA3/RDNA4 GPUs; skips with exit 77 without one).
// Verifies: device_caps() / require_mma(), HipKvMemory + KvPool/KvStore round-trip + dev_bytes(),
// wave32 warp-sync wrappers (including divergent half-wave and sparse-mask reduce_or) + native sudot4, and hipBLAS SGEMM.
#include "dev_alloc.cuh"
#include "device_caps.hpp"
#include "hip_caps_rules.hpp"
#include "hip_device.cuh"
#include "kv_store.hpp"
#include "registry.hpp"

#include <cuda_runtime.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

namespace {

int g_fails = 0;
void check(bool ok, const char * what) {
    std::printf("%-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fails;
}

struct ScopedStream {
    hipStream_t s = nullptr;
    ~ScopedStream() {
        if (s) {
            (void) hipStreamSynchronize(s);
            (void) hipStreamDestroy(s);
        }
    }
};

struct ScopedHipBlas {
    hipblasHandle_t h = nullptr;
    ~ScopedHipBlas() {
        if (h) (void) hipblasDestroy(h);
    }
};

struct ScopedHostBuf {
    tqllm::KvMemory & mem;
    void * p = nullptr;
    ~ScopedHostBuf() {
        if (p) mem.host_free(p);
    }
};

// Always launched as <<<1, 32>>> (one wave32).
__global__ void k_wave32_and_dp4a(const int * a_s8, const int * b_s8, const unsigned int * a_u8,
                                  const int * c_in, int * out_s8, int * out_u8s8,
                                  int * out_wave_info) {
    const int tid = int(threadIdx.x);
    out_s8[tid] = tqllm_hip::dp4a_s8(a_s8[tid], b_s8[tid], c_in[tid]);
    out_u8s8[tid] = tqllm_hip::dp4a_u8s8(a_u8[tid], b_s8[tid], c_in[tid]);

    int sum = tid + 1;
    for (int off = 16; off > 0; off >>= 1) sum += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, sum, off);
    const int down1 = tqllm_hip::shfl_down(tqllm_hip::kWave32Mask, tid, 1u);
    const uint32_t even_mask = tqllm_hip::ballot(tqllm_hip::kWave32Mask, (tid & 1) == 0);
    const unsigned int full_or = tqllm_hip::reduce_or(tqllm_hip::kWave32Mask, 1u << (tid & 15));

    // Divergent 16-lane half-wave reduce_or: low half gets 0x0000ffff, high half gets 0xffff0000.
    const uint32_t half_mask = (tid < 16) ? 0x0000ffffu : 0xffff0000u;
    const unsigned int half_or = tqllm_hip::reduce_or(half_mask, 1u << tid);

    // Sparse-mask reduce_or on lanes 0 and 2: 0x00000002 | 0x00000004 == 0x00000006 (catches logical || bug).
    unsigned int sparse_or = 0u;
    if (tid == 0 || tid == 2) {
        sparse_or = tqllm_hip::reduce_or(0x00000005u, tid == 0 ? 0x2u : 0x4u);
    }

    if (tid == 0) {
        out_wave_info[0] = warpSize;
        out_wave_info[1] = sum;
        out_wave_info[2] = down1;
        out_wave_info[3] = static_cast<int>(even_mask);
        out_wave_info[4] = static_cast<int>(full_or);
        out_wave_info[5] = static_cast<int>(half_or);
        out_wave_info[7] = static_cast<int>(sparse_or);
    }
    if (tid == 16) {
        out_wave_info[6] = static_cast<int>(half_or);
    }
}

template <class AByte>
int ref_dp4a(uint32_t a, int b, int c) {
    int acc = c;
    for (int i = 0; i < 4; ++i) {
        const AByte av = static_cast<AByte>((a >> (8 * i)) & 0xffu);
        const int8_t bv = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        acc += int(av) * int(bv);
    }
    return acc;
}

int pack4_s8(int8_t x0, int8_t x1, int8_t x2, int8_t x3) {
    return int(uint32_t(uint8_t(x0)) | (uint32_t(uint8_t(x1)) << 8) |
               (uint32_t(uint8_t(x2)) << 16) | (uint32_t(uint8_t(x3)) << 24));
}

unsigned int pack4_u8(uint8_t x0, uint8_t x1, uint8_t x2, uint8_t x3) {
    return uint32_t(x0) | (uint32_t(x1) << 8) | (uint32_t(x2) << 16) | (uint32_t(x3) << 24);
}

void test_device_caps() {
    const tqllm::DeviceCaps caps = tqllm::device_caps();
    check(caps.cc == 0 && !caps.mma_m16n8 && !caps.ldmatrix, "device_caps reports non-NVIDIA (no mma_m16n8 / ldmatrix)");
    check(caps.dp4a && caps.sm_count > 0, "device_caps reports wave32 RDNA3/4 dp4a and positive CU count");
    bool threw = false;
    try {
        tqllm::require_mma("hip_device_test");
    } catch (const std::runtime_error &) {
        threw = true;
    }
    check(threw, "require_mma refuses cleanly on HIP");
}

void test_kv_memory_and_store(hipStream_t stream) {
    auto mem = tqllm::make_kv_memory(stream);
    check(mem != nullptr && mem->granule() == 0, "make_kv_memory returns HipKvMemory with granule() == 0");

    const size_t before = tqllm_cuda::dev_bytes();
    const tqllm::KvGeometry geo{/*layers=*/2, /*key_row=*/256, /*value_row=*/256, /*page=*/16, /*device_rows=*/-1};
    {
        tqllm::KvPool pool(*mem, geo, /*device_pages=*/2, /*host_pages=*/1);
        check(tqllm_cuda::dev_bytes() == before + pool.bytes(tqllm::KvTier::device),
              "KvPool device pages are counted in dev_bytes()");

        auto store = tqllm::kv_store_policy("paged")->make(pool, /*max_positions=*/32);
        check(store->reserve(16), "paged KvStore reserves 16 positions");

        const size_t row_bytes = 256;
        std::vector<uint8_t> src(row_bytes), dst(row_bytes, 0);
        for (size_t i = 0; i < row_bytes; ++i) src[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xffu);

        ScopedHostBuf h_src{*mem, mem->host_alloc(row_bytes)};
        ScopedHostBuf h_dst{*mem, mem->host_alloc(row_bytes)};
        check(h_src.p != nullptr && h_dst.p != nullptr, "HipKvMemory host_alloc succeeds");
        if (h_src.p && h_dst.p) {
            std::memcpy(h_src.p, src.data(), row_bytes);
            void * k_row = store->row(0, /*key=*/true, /*pos=*/3);
            void * v_row = store->row(1, /*key=*/false, /*pos=*/7);
            check(k_row != nullptr && v_row != nullptr, "KvStore returns valid device row pointers");
            if (k_row && v_row) {
                mem->copy(k_row, h_src.p, row_bytes);
                mem->copy(v_row, k_row, row_bytes);
                mem->copy(h_dst.p, v_row, row_bytes);
                mem->sync();
                const bool synced = hipGetLastError() == hipSuccess;
                check(synced, "HipKvMemory sync succeeds");
                if (synced) {
                    std::memcpy(dst.data(), h_dst.p, row_bytes);
                    check(src == dst, "HipKvMemory H2D -> D2D -> D2H copy is byte-exact");
                }
            }
        }
    }
    check(tqllm_cuda::dev_bytes() == before, "KvPool destruction returns dev_bytes() to baseline");
}

void test_wave32_and_sudot4(hipStream_t stream) {
    constexpr int kN = 32;
    std::vector<int> h_a(kN), h_b(kN), h_c(kN), got_s8(kN, 0), got_u8(kN, 0);
    std::vector<unsigned int> h_au(kN);
    h_a[0] = pack4_s8(-128, 127, -1, 64);
    h_b[0] = pack4_s8(-128, -128, 127, -3);
    h_au[0] = pack4_u8(255, 128, 1, 0);
    h_c[0] = -1000;
    for (int i = 1; i < kN; ++i) {
        h_a[size_t(i)] = pack4_s8(int8_t(i * 7 - 100), int8_t(-i * 3), int8_t(i * 5 - 40), int8_t(127 - i));
        h_b[size_t(i)] = pack4_s8(int8_t(50 - i * 4), int8_t(i * 2 - 30), int8_t(-128 + i), int8_t(i - 16));
        h_au[size_t(i)] = pack4_u8(uint8_t(i * 8), uint8_t(255 - i * 5), uint8_t(i * 3 + 1), uint8_t(128 + i));
        h_c[size_t(i)] = (i & 1) ? i * 17 : -i * 19;
    }

    tqllm_cuda::DevBuf d_a(kN * sizeof(int)), d_b(kN * sizeof(int)), d_au(kN * sizeof(unsigned int)),
        d_c(kN * sizeof(int)), d_out_s8(kN * sizeof(int)), d_out_u8(kN * sizeof(int)), d_info(8 * sizeof(int));
    const bool upload_ok =
        hipMemcpyAsync(d_a.p, h_a.data(), kN * sizeof(int), hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_b.p, h_b.data(), kN * sizeof(int), hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_au.p, h_au.data(), kN * sizeof(unsigned int), hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_c.p, h_c.data(), kN * sizeof(int), hipMemcpyHostToDevice, stream) == hipSuccess;
    check(upload_ok, "upload wave32/sudot4 inputs");

    int info[8] = {};
    bool run_ok = false;
    if (upload_ok) {
        k_wave32_and_dp4a<<<1, 32, 0, stream>>>(d_a.as<int>(), d_b.as<int>(), d_au.as<unsigned int>(),
                                                d_c.as<int>(), d_out_s8.as<int>(), d_out_u8.as<int>(),
                                                d_info.as<int>());
        run_ok = hipGetLastError() == hipSuccess &&
                 hipMemcpyAsync(got_s8.data(), d_out_s8.p, kN * sizeof(int), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                 hipMemcpyAsync(got_u8.data(), d_out_u8.p, kN * sizeof(int), hipMemcpyDeviceToHost, stream) == hipSuccess &&
                 hipMemcpyAsync(info, d_info.p, sizeof(info), hipMemcpyDeviceToHost, stream) == hipSuccess;
    }
    const bool synced = hipStreamSynchronize(stream) == hipSuccess;
    check(run_ok && synced, "wave32/sudot4 kernel launch and copyback");
    if (!run_ok || !synced) return;

    check(info[0] == 32 && info[1] == 528 && info[2] == 1 &&
              static_cast<uint32_t>(info[3]) == 0x55555555u &&
              static_cast<uint32_t>(info[4]) == 0x0000ffffu &&
              static_cast<uint32_t>(info[5]) == 0x0000ffffu &&
              static_cast<uint32_t>(info[6]) == 0xffff0000u &&
              static_cast<uint32_t>(info[7]) == 0x00000006u,
          "wave32 warpSize, shfl, ballot, full/half/sparse reduce_or exact");

    bool s8_ok = true, u8_ok = true;
    for (int i = 0; i < kN; ++i) {
        if (got_s8[size_t(i)] != ref_dp4a<int8_t>(static_cast<uint32_t>(h_a[size_t(i)]), h_b[size_t(i)], h_c[size_t(i)]))
            s8_ok = false;
        if (got_u8[size_t(i)] != ref_dp4a<uint8_t>(h_au[size_t(i)], h_b[size_t(i)], h_c[size_t(i)]))
            u8_ok = false;
    }
    check(s8_ok && u8_ok, "native sudot4 dp4a_s8 and dp4a_u8s8 match CPU reference");
}

void test_hipblas_sgemm(hipStream_t stream) {
    constexpr int M = 4, N = 4, K = 4;
    std::vector<float> h_a(M * K), h_b(K * N), h_c(M * N, 0.0f), ref(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) h_a[size_t(i)] = float((i % 7) - 3) * 0.5f;
    for (int i = 0; i < K * N; ++i) h_b[size_t(i)] = float(((i * 3) % 5) - 2) * 0.25f;
    for (int c = 0; c < N; ++c)
        for (int r = 0; r < M; ++r)
            for (int k = 0; k < K; ++k)
                ref[size_t(r + c * M)] += h_a[size_t(r + k * M)] * h_b[size_t(k + c * K)];

    tqllm_cuda::DevBuf d_a(h_a.size() * sizeof(float)), d_b(h_b.size() * sizeof(float)),
        d_c(h_c.size() * sizeof(float));
    ScopedHipBlas blas;
    const bool setup_ok = hipblasCreate(&blas.h) == HIPBLAS_STATUS_SUCCESS &&
                          hipblasSetStream(blas.h, stream) == HIPBLAS_STATUS_SUCCESS &&
                          hipMemcpyAsync(d_a.p, h_a.data(), d_a.bytes, hipMemcpyHostToDevice, stream) == hipSuccess &&
                          hipMemcpyAsync(d_b.p, h_b.data(), d_b.bytes, hipMemcpyHostToDevice, stream) == hipSuccess;
    const float alpha = 1.0f, beta = 0.0f;
    const bool submitted = setup_ok &&
                           hipblasSgemm(blas.h, HIPBLAS_OP_N, HIPBLAS_OP_N, M, N, K, &alpha,
                                        d_a.as<float>(), M, d_b.as<float>(), K, &beta, d_c.as<float>(), M) ==
                               HIPBLAS_STATUS_SUCCESS &&
                           hipMemcpyAsync(h_c.data(), d_c.p, d_c.bytes, hipMemcpyDeviceToHost, stream) == hipSuccess;
    const bool synced = hipStreamSynchronize(stream) == hipSuccess;

    bool vals_ok = submitted && synced;
    for (size_t i = 0; vals_ok && i < h_c.size(); ++i) {
        if (!std::isfinite(h_c[i]) || std::fabs(h_c[i] - ref[i]) > 1e-5f) vals_ok = false;
    }
    check(vals_ok, "hipBLAS SGEMM matches CPU reference");
}

void test_builtin_refusal() {
    const tqllm::EngineEntry * ent = tqllm::find_engine("unported_model.gguf");
    bool refused = false;
    if (ent && ent->make) {
        try {
            (void) ent->make("unported_model.gguf", "", 1024, 1, tqllm::EngineOptions{});
        } catch (const std::invalid_argument & ex) {
            refused = std::strstr(ex.what(), "HIP backend") != nullptr;
        }
    }
    check(refused, "builtin_hip refuses unported models cleanly");
}

void test_shim_ptds_and_peer(hipStream_t stream, int dev) {
    cudaEvent_t ev = nullptr;
    const bool ev_ok = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess &&
                       cudaEventRecordWithFlags(ev, nullptr, 0) == cudaSuccess &&
                       cudaEventSynchronize(ev) == cudaSuccess;
    if (ev) (void) cudaEventDestroy(ev);
    check(ev_ok, "shim cudaEventRecordWithFlags works on null per-thread stream");

    // Capture same-device cudaMemcpyPeerAsync in a HIP graph and replay with updated source data.
    tqllm_cuda::DevBuf d_src(sizeof(int)), d_dst(sizeof(int));
    int v1 = 111, v2 = 222, got1 = 0, got2 = 0;
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ge = nullptr;
    bool ok = cudaMemcpyAsync(d_src.p, &v1, sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
              cudaStreamSynchronize(stream) == cudaSuccess &&
              cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpyPeerAsync(d_dst.p, dev, d_src.p, dev, sizeof(int), stream) == cudaSuccess &&
             cudaStreamEndCapture(stream, &gr) == cudaSuccess && gr != nullptr;
    }
    size_t nodes = 0;
    if (ok) ok = cudaGraphGetNodes(gr, nullptr, &nodes) == cudaSuccess && nodes >= 1 &&
                 cudaGraphInstantiate(&ge, gr, 0) == cudaSuccess && ge != nullptr;
    if (gr) (void) cudaGraphDestroy(gr);
    if (ok) {
        ok = cudaGraphLaunch(ge, stream) == cudaSuccess &&
             cudaMemcpyAsync(&got1, d_dst.p, sizeof(int), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
             cudaStreamSynchronize(stream) == cudaSuccess &&
             cudaMemcpyAsync(d_src.p, &v2, sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
             cudaGraphLaunch(ge, stream) == cudaSuccess &&
             cudaMemcpyAsync(&got2, d_dst.p, sizeof(int), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
             cudaStreamSynchronize(stream) == cudaSuccess;
    }
    if (ge) (void) cudaGraphExecDestroy(ge);
    check(ok && got1 == v1 && got2 == v2, "shim cudaMemcpyPeerAsync captures same-device D2D and replays");

    // Cross-device cudaMemcpyPeerAsync inside active capture must invalidate capture, set last error, and clear *out.
    cudaGraph_t bad_gr = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
    const bool began = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    bool cross_inv = false;
    if (began) {
        const cudaError_t peer_same = cudaMemcpyPeerAsync(d_dst.p, dev, d_src.p, dev, sizeof(int), stream);
        const cudaError_t peer_cross = cudaMemcpyPeerAsync(d_dst.p, dev + 1, d_src.p, dev, sizeof(int), stream);
        const cudaError_t last_e = cudaGetLastError();
        const cudaError_t end_e = cudaStreamEndCapture(stream, &bad_gr);
        (void) cudaGetLastError();
        cross_inv = peer_same == cudaSuccess && peer_cross == hipErrorStreamCaptureUnsupported &&
                    last_e == hipErrorStreamCaptureUnsupported &&
                    end_e == cudaErrorStreamCaptureInvalidated && bad_gr == nullptr;
    }
    check(began && cross_inv, "shim captured cross-device cudaMemcpyPeerAsync invalidates capture and clears *out");

    // Non-invalidated cudaStreamEndCapture error must clear *out (ROCm 7.1.1 otherwise writes stack garbage).
    cudaGraph_t stale = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
    const cudaError_t end_idle = cudaStreamEndCapture(stream, &stale);
    (void) cudaGetLastError();
    check(end_idle != cudaSuccess && stale == nullptr, "shim cudaStreamEndCapture clears *out on non-invalidated error");

    // Invalid same-device index must still be rejected by cudaMemcpyPeerAsync.
    const cudaError_t bad_dev = cudaMemcpyPeerAsync(d_dst.p, -1, d_src.p, -1, sizeof(int), stream);
    (void) cudaGetLastError();
    check(bad_dev != cudaSuccess, "shim cudaMemcpyPeerAsync rejects invalid same-device index");
}

}  // namespace

int main() {
    int count = 0;
    const hipError_t e = hipGetDeviceCount(&count);
    if (e == hipErrorNoDevice || (e == hipSuccess && count < 1)) {
        (void) hipGetLastError();
        std::puts("SKIP: no HIP device available");
        return 77;
    }
    if (e != hipSuccess) {
        std::fprintf(stderr, "FAIL: hipGetDeviceCount: %s\n", hipGetErrorString(e));
        return 1;
    }

    int chosen = -1;
    for (int d = 0; d < count; ++d) {
        hipDeviceProp_t prop{};
        const hipError_t pe = hipGetDeviceProperties(&prop, d);
        if (pe != hipSuccess) {
            std::fprintf(stderr, "FAIL: hipGetDeviceProperties(%d): %s\n", d, hipGetErrorString(pe));
            return 1;
        }
        if (prop.warpSize == 32 && tqllm::hip_is_wave32_rdna_arch(prop.gcnArchName)) {
            chosen = d;
            break;
        }
    }
    if (chosen < 0) {
        std::puts("SKIP: no wave32 RDNA3/RDNA4 HIP device available");
        return 77;
    }
    if (hipSetDevice(chosen) != hipSuccess) {
        std::fprintf(stderr, "FAIL: hipSetDevice(%d)\n", chosen);
        return 1;
    }

    try {
        ScopedStream stream;
        if (hipStreamCreateWithFlags(&stream.s, hipStreamNonBlocking) != hipSuccess) {
            std::fprintf(stderr, "FAIL: hipStreamCreateWithFlags\n");
            return 1;
        }
        test_device_caps();
        test_builtin_refusal();
        test_kv_memory_and_store(stream.s);
        test_wave32_and_sudot4(stream.s);
        test_hipblas_sgemm(stream.s);
        test_shim_ptds_and_peer(stream.s, chosen);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL: unhandled exception: %s\n", ex.what());
        return 1;
    }

    if (g_fails) {
        std::fprintf(stderr, "hip_device: %d failure(s)\n", g_fails);
        return 1;
    }
    std::puts("hip_device: ok");
    return 0;
}
