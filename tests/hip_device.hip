// AMD ROCm/HIP device & runtime foundation smoke test (runs on wave32 RDNA3/RDNA4 GPUs; skips with exit 77 without one).
// Verifies: device_caps() / require_mma(), HipKvMemory + KvPool/KvStore round-trip + dev_bytes(),
// wave32 warp-sync wrappers (including divergent half-wave and sparse-mask reduce_or) + native sudot4, and hipBLAS SGEMM.
#include "dev_alloc.cuh"
#include "device_caps.hpp"
#include "device_free_cuda.hpp"
#include "ds41_fp4_hip.cuh"
#include "hip_caps_rules.hpp"
#include "hip_device.cuh"
#include "hip_wmma.cuh"
#include "kv_store.hpp"
#include "mxfp4_hip.cuh"
#include "os_file.hpp"
#include "registry.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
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

// Comprehensive probe of shim/cuda_runtime.h + hip_device.cuh wave32 fast paths:
//   - shfl_xor: constant {1,2,4,8,16} (mov_dpp / ds_swizzle / permlanex16), non-pow2 (3), runtime mask,
//               sub-wave widths {2,4,8,16}, PTX/ROCm out-of-width behavior, divergent EXEC masks (half-wave
//               and sparse cross-half {0,16}), signed int masks, and wave-uniform SGPR -> mov_dpp -> V_OR3_B32.
//   - shfl: constant {0,7,-1} (readlane), sub-wave width=8, runtime divergent src, divergent-EXEC readlane,
//           and direct tqllm_hip::shfl delegation.
//   - shfl_up / shfl_down: full-wave (width=32) & sub-wave (width=8) clamping.
//   - ballot_sync / any_sync / match_any_sync: full & divergent-EXEC masks (including signed int masks).
//   - value types: int, int16_t (negative), float, uint64_t, double (full 64-bit lo+hi), __half, __half2,
//                  __nv_bfloat16, __nv_bfloat162.
constexpr int kWarpProbeCols = 36;
__global__ void __launch_bounds__(32) k_warp_sync_probe(int rt_mask, int uniform_sgpr, int * __restrict__ out) {
    const int tid = int(threadIdx.x);
    const int v = 100 + tid;
    int * row = out + tid * kWarpProbeCols;

    // 0..4: constant pow2 xor at width=32 (DPP 0xB1, DPP 0x4E, swizzle 0x101F, swizzle 0x201F, permlanex16)
    row[0] = __shfl_xor_sync(0xffffffffu, v, 1, 32);
    row[1] = __shfl_xor_sync(0xffffffffu, v, 2, 32);
    row[2] = __shfl_xor_sync(0xffffffffu, v, 4, 32);
    row[3] = __shfl_xor_sync(0xffffffffu, v, 8, 32);
    row[4] = __shfl_xor_sync(0xffffffffu, v, 16, 32);
    // 5..6: non-pow2 constant (3) and runtime lane_mask (fallback to __shfl_xor)
    row[5] = __shfl_xor_sync(0xffffffffu, v, 3, 32);
    row[6] = __shfl_xor_sync(0xffffffffu, v, rt_mask, 32);
    // 7..10: sub-wave widths {2, 4, 8} + out-of-width lane_mask=8 at width=8 (clamps >= seg+8, reads earlier group)
    row[7] = __shfl_xor_sync(0xffffffffu, v, 1, 2);
    row[8] = __shfl_xor_sync(0xffffffffu, v, 2, 4);
    row[9] = __shfl_xor_sync(0xffffffffu, v, 4, 8);
    row[10] = __shfl_xor_sync(0xffffffffu, v, 8, 8);
    // 11: divergent half-wave EXEC with signed int mask (0x0000ffff) / unsigned (0xffff0000u), xor={8,4,2,1} + readlane
    int div_xor = -1;
    if (tid < 16) {
        int a = __shfl_xor_sync(0x0000ffff, v, 8, 16);
        a = __shfl_xor_sync(0x0000ffff, a, 4, 16);
        a = __shfl_xor_sync(0x0000ffff, a, 2, 16);
        a = __shfl_xor_sync(0x0000ffff, a, 1, 16);
        div_xor = a + __shfl_sync(0x0000ffff, v, 3, 32);
    } else {
        int a = __shfl_xor_sync(0xffff0000u, v, 8, 16);
        a = __shfl_xor_sync(0xffff0000u, a, 4, 16);
        a = __shfl_xor_sync(0xffff0000u, a, 2, 16);
        a = __shfl_xor_sync(0xffff0000u, a, 1, 16);
        div_xor = a + __shfl_sync(0xffff0000u, v, 19, 32);
    }
    row[11] = div_xor;
    // 12: sparse cross-half EXEC ({0, 16}) with permlanex16 (xor 16) + SGPR->mov_dpp->V_OR3_B32 gfx12 regression
    int cross_or = 0;
    if ((tid & 15) == 0) {
        cross_or = __shfl_xor_sync(0x00010001, v, 16, 32);
    }
    const int sgpr_from_rl = __shfl_sync(0xffffffffu, v, 7, 32);
    const int dpp_sgpr = __shfl_xor_sync(0xffffffffu, uniform_sgpr, 1, 32) |
                         __shfl_xor_sync(0xffffffffu, sgpr_from_rl, 2, 32) | v;
    row[12] = cross_or + dpp_sgpr;
    // 13..17: shfl constant readlane {0, 7, -1}, sub-wave width=8 src=3, runtime divergent src, direct tqllm_hip::shfl
    row[13] = tqllm_hip::shfl(0xffffffffu, v, 0, 32);
    row[14] = __shfl_sync(0xffffffffu, v, 7, 32);
    row[15] = __shfl_sync(0xffffffffu, v, -1, 32);
    row[16] = __shfl_sync(0xffffffffu, v, 3, 8);
    row[17] = __shfl_sync(0xffffffffu, v, (tid * 7 + 3) & 31, 32);
    // 18..21: shfl_up & shfl_down full-wave (width=32, delta=5) & sub-wave (width=8, delta=3) clamping
    row[18] = __shfl_up_sync(0xffffffffu, v, 5u, 32);
    row[19] = __shfl_down_sync(0xffffffffu, v, 5u, 32);
    row[20] = __shfl_up_sync(0xffffffffu, v, 3u, 8);
    row[21] = __shfl_down_sync(0xffffffffu, v, 3u, 8);
    // 22..25: ballot_sync, any_sync (full + divergent EXEC where inactive lanes would be true), match_any_sync
    int div_bal = 0, div_any = 0, div_match = 0;
    if (tid < 16) {
        div_bal = static_cast<int>(__ballot_sync(0x0000ffff, (tid % 3) == 0));
        div_any = __any_sync(0x0000ffff, tid == 20);
        div_match = static_cast<int>(__match_any_sync(0x0000ffff, tid & 3));
    } else {
        div_bal = static_cast<int>(__ballot_sync(0xffff0000u, (tid % 3) == 0));
        div_any = __any_sync(0xffff0000u, tid == 20);
        div_match = static_cast<int>(__match_any_sync(0xffff0000u, tid & 3));
    }
    row[22] = div_bal;
    row[23] = (div_any << 1) | __any_sync(0xffffffffu, tid == 31);
    row[24] = static_cast<int>(__match_any_sync(0xffffffffu, tid & 7));
    row[25] = div_match;
    // 26..35: float, negative int16_t, __half, __half2, __nv_bfloat16, __nv_bfloat162, double (lo+hi), uint64_t (lo+hi)
    const float fv = float(tid) * 0.375f - 4.25f;
    const int16_t i16v = static_cast<int16_t>(-300 - tid * 7);
    const __half hv = __float2half_rn(float(tid) + 0.5f);
    const __half2 h2v = __halves2half2(hv, __float2half_rn(-float(tid) - 1.25f));
    const __nv_bfloat16 bv = __float2bfloat16_rn(float(tid) - 10.0f);
    const __nv_bfloat162 b2v = __halves2bfloat162(bv, __float2bfloat16_rn(float(tid) + 1.0f));
    const uint64_t u64v = (uint64_t(0x13572468u + uint32_t(tid) * 0x10203u) << 32) |
                          uint64_t(0x9abcdef0u ^ (uint32_t(tid) * 0x01010101u));
    const double dv = __longlong_as_double(
        static_cast<long long>((uint64_t(0x3ff00000u + uint32_t(tid) * 0x100u) << 32) |
                               uint64_t(0x12345678u + uint32_t(tid) * 0x9e3779b1u)));
    const float fv_x = __shfl_xor_sync(0xffffffffu, fv, 1, 32);
    const int16_t i16_x = __shfl_xor_sync(
        0xffffffffu, __shfl_down_sync(0xffffffffu, __shfl_up_sync(0xffffffffu, i16v, 2u, 32), 1u, 32), 16, 32);
    const __half hv_x = __shfl_xor_sync(0xffffffffu, hv, 16, 32);
    const __half2 h2_x = __shfl_xor_sync(0xffffffffu, h2v, 4, 32);
    const __nv_bfloat16 bv_s = __shfl_sync(0xffffffffu, bv, 5, 32);
    const __nv_bfloat162 b2_x = __shfl_xor_sync(0xffffffffu, b2v, 2, 32);
    const double dv_x = __shfl_xor_sync(0xffffffffu, dv, 4, 32);
    const uint64_t u64_s = __shfl_sync(0xffffffffu, u64v, 9, 32);
    const uint64_t dv_bits = static_cast<uint64_t>(__double_as_longlong(dv_x));
    row[26] = __float_as_int(fv_x);
    row[27] = static_cast<int>(i16_x);
    row[28] = static_cast<int>(__half_as_ushort(hv_x));
    row[29] = static_cast<int>(uint32_t(__half_as_ushort(__low2half(h2_x))) |
                               (uint32_t(__half_as_ushort(__high2half(h2_x))) << 16));
    row[30] = static_cast<int>(__bfloat16_as_ushort(bv_s));
    row[31] = static_cast<int>(uint32_t(__bfloat16_as_ushort(b2_x.x)) |
                               (uint32_t(__bfloat16_as_ushort(b2_x.y)) << 16));
    row[32] = static_cast<int>(static_cast<uint32_t>(dv_bits & 0xffffffffull));
    row[33] = static_cast<int>(static_cast<uint32_t>(dv_bits >> 32));
    row[34] = static_cast<int>(static_cast<uint32_t>(u64_s & 0xffffffffull));
    row[35] = static_cast<int>(static_cast<uint32_t>(u64_s >> 32));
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
    check(caps.cc == 0 && !caps.mma_m16n8 && !caps.ldmatrix && !caps.graph_side_branches &&
              !tqllm::has_graph_side_branches(),
          "device_caps reports non-NVIDIA (no mma_m16n8 / ldmatrix / graph_side_branches)");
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
    int dev = 0, vmm_attr = 0;
    const bool got_attr = hipGetDevice(&dev) == hipSuccess &&
                          hipDeviceGetAttribute(&vmm_attr, hipDeviceAttributeVirtualMemoryManagementSupported, dev) ==
                              hipSuccess;
    check(mem != nullptr && got_attr, "make_kv_memory returns HipKvMemory and VMM attribute query succeeds");
    if (!mem) return;
    if (vmm_attr) {
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = dev;
        size_t hw_min = 0;
        const bool got_min =
            hipMemGetAllocationGranularity(&hw_min, &prop, hipMemAllocationGranularityMinimum) == hipSuccess && hw_min > 0;
        const size_t g = mem->granule();
        check(got_min && g >= (size_t(2) << 20) && (g % hw_min) == 0,
              "HipKvMemory granule() >= 2 MiB and multiple of hardware minimum");
    } else {
        check(mem->granule() == 0, "HipKvMemory granule() == 0 when VMM attribute is unsupported");
    }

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

    // Exhaustive wave32 warp-sync fast-path probe (poisoned output buffer)
    tqllm_cuda::DevBuf d_probe(size_t(32 * kWarpProbeCols) * sizeof(int));
    std::vector<int> got_p(size_t(32 * kWarpProbeCols), 0);
    constexpr int kUniformSgpr = 0x13572468;
    const bool p_ok =
        hipMemsetAsync(d_probe.p, 0xa5, d_probe.bytes, stream) == hipSuccess;
    if (p_ok) {
        k_warp_sync_probe<<<1, 32, 0, stream>>>(5, kUniformSgpr, d_probe.as<int>());
    }
    const bool p_run = p_ok && hipGetLastError() == hipSuccess &&
        hipMemcpyAsync(got_p.data(), d_probe.p, d_probe.bytes, hipMemcpyDeviceToHost, stream) == hipSuccess &&
        hipStreamSynchronize(stream) == hipSuccess;
    bool probe_exact = p_run;
    uint32_t expected_mod3 = 0u;
    for (int l = 0; l < 32; ++l) {
        if ((l % 3) == 0) expected_mod3 |= (1u << l);
    }
    for (int tid = 0; tid < 32 && probe_exact; ++tid) {
        const int * r = got_p.data() + tid * kWarpProbeCols;
        const auto exp_v = [](int lane) { return 100 + lane; };
        const int seg8 = tid & ~7;
        const uint32_t dmask = (tid < 16) ? 0x0000ffffu : 0xffff0000u;
        const int exp_div_rl = (tid < 16) ? exp_v(3) : exp_v(19);
        const int exp_cross = ((tid & 15) == 0) ? exp_v(tid ^ 16) : 0;
        const int exp_dpp_sgpr = kUniformSgpr | exp_v(7) | exp_v(tid);
        uint32_t exp_match_full = 0u, exp_match_div = 0u;
        for (int l = 0; l < 32; ++l) {
            if ((l & 7) == (tid & 7)) exp_match_full |= (1u << l);
            if ((l & 3) == (tid & 3) && ((l < 16) == (tid < 16))) exp_match_div |= (1u << l);
        }
        const float exp_f = float(tid ^ 1) * 0.375f - 4.25f;
        int exp_f_bits = 0;
        std::memcpy(&exp_f_bits, &exp_f, sizeof exp_f_bits);
        const int i16_s1 = (tid ^ 16);
        const int i16_s2 = (i16_s1 + 1 >= 32) ? i16_s1 : (i16_s1 + 1);
        const int i16_s3 = (i16_s2 - 2 < 0) ? i16_s2 : (i16_s2 - 2);
        const int16_t exp_i16 = static_cast<int16_t>(-300 - i16_s3 * 7);
        const __half exp_h = __float2half_rn(float(tid ^ 16) + 0.5f);
        const __half exp_h2_lo = __float2half_rn(float(tid ^ 4) + 0.5f);
        const __half exp_h2_hi = __float2half_rn(-float(tid ^ 4) - 1.25f);
        const int exp_h2_bits = static_cast<int>(uint32_t(__half_as_ushort(exp_h2_lo)) |
                                                 (uint32_t(__half_as_ushort(exp_h2_hi)) << 16));
        const __nv_bfloat16 exp_b = __float2bfloat16_rn(5.0f - 10.0f);
        const __nv_bfloat16 exp_b2_lo = __float2bfloat16_rn(float(tid ^ 2) - 10.0f);
        const __nv_bfloat16 exp_b2_hi = __float2bfloat16_rn(float(tid ^ 2) + 1.0f);
        const int exp_b2_bits = static_cast<int>(uint32_t(__bfloat16_as_ushort(exp_b2_lo)) |
                                                 (uint32_t(__bfloat16_as_ushort(exp_b2_hi)) << 16));
        const uint32_t d_src = static_cast<uint32_t>(tid ^ 4);
        const uint64_t exp_d_bits = (uint64_t(0x3ff00000u + d_src * 0x100u) << 32) |
                                    uint64_t(0x12345678u + d_src * 0x9e3779b1u);
        const uint64_t exp_u64 = (uint64_t(0x13572468u + 9u * 0x10203u) << 32) |
                                 uint64_t(0x9abcdef0u ^ (9u * 0x01010101u));
        const int expected[kWarpProbeCols] = {
            exp_v(tid ^ 1),
            exp_v(tid ^ 2),
            exp_v(tid ^ 4),
            exp_v(tid ^ 8),
            exp_v(tid ^ 16),
            exp_v(tid ^ 3),
            exp_v(tid ^ 5),
            exp_v(tid ^ 1),
            exp_v(tid ^ 2),
            exp_v(tid ^ 4),
            exp_v(((tid ^ 8) >= seg8 + 8) ? tid : (tid ^ 8)),
            exp_v(tid ^ 15) + exp_div_rl,
            exp_cross + exp_dpp_sgpr,
            exp_v(0),
            exp_v(7),
            exp_v(31),
            exp_v(seg8 + 3),
            exp_v((tid * 7 + 3) & 31),
            exp_v((tid - 5 < 0) ? tid : (tid - 5)),
            exp_v((tid + 5 >= 32) ? tid : (tid + 5)),
            exp_v((tid - 3 < seg8) ? tid : (tid - 3)),
            exp_v((tid + 3 >= seg8 + 8) ? tid : (tid + 3)),
            static_cast<int>(expected_mod3 & dmask),
            (((tid >= 16) ? 1 : 0) << 1) | 1,
            static_cast<int>(exp_match_full),
            static_cast<int>(exp_match_div),
            exp_f_bits,
            static_cast<int>(exp_i16),
            static_cast<int>(__half_as_ushort(exp_h)),
            exp_h2_bits,
            static_cast<int>(__bfloat16_as_ushort(exp_b)),
            exp_b2_bits,
            static_cast<int>(static_cast<uint32_t>(exp_d_bits & 0xffffffffull)),
            static_cast<int>(static_cast<uint32_t>(exp_d_bits >> 32)),
            static_cast<int>(static_cast<uint32_t>(exp_u64 & 0xffffffffull)),
            static_cast<int>(static_cast<uint32_t>(exp_u64 >> 32)),
        };
        for (int c = 0; c < kWarpProbeCols; ++c) {
            if (r[c] != expected[c]) {
                std::fprintf(stderr, "FAIL: k_warp_sync_probe mismatch tid=%d col=%d got=0x%08x expected=0x%08x\n",
                             tid, c, static_cast<uint32_t>(r[c]), static_cast<uint32_t>(expected[c]));
                probe_exact = false;
                break;
            }
        }
    }
    check(probe_exact, "wave32 warp-sync DPP/swizzle/permlanex16/readlane/match_any/types exact");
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

void write_minimal_arch_gguf(const std::filesystem::path & path, const std::string & arch) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    const char magic[4] = {'G', 'G', 'U', 'F'};
    const uint32_t ver = 3u;
    const uint64_t n_tensors = 0ull, n_kv = 1ull;
    const std::string key = "general.architecture";
    const uint64_t klen = key.size(), vlen = arch.size();
    const uint32_t ktype = 8u;  // GGUF_TYPE_STRING
    f.write(magic, 4);
    f.write(reinterpret_cast<const char *>(&ver), sizeof ver);
    f.write(reinterpret_cast<const char *>(&n_tensors), sizeof n_tensors);
    f.write(reinterpret_cast<const char *>(&n_kv), sizeof n_kv);
    f.write(reinterpret_cast<const char *>(&klen), sizeof klen);
    f.write(key.data(), std::streamsize(key.size()));
    f.write(reinterpret_cast<const char *>(&ktype), sizeof ktype);
    f.write(reinterpret_cast<const char *>(&vlen), sizeof vlen);
    f.write(arch.data(), std::streamsize(arch.size()));
}

void test_builtin_refusal() {
    auto refuses_hip = [](const std::string & path) {
        const tqllm::EngineEntry * ent = tqllm::find_engine(path);
        if (!ent || !ent->make || ent->name != "unported-hip") return false;
        try {
            (void) ent->make(path, "", 1024, 1, tqllm::EngineOptions{});
        } catch (const std::invalid_argument & ex) {
            return std::strstr(ex.what(), "HIP backend") != nullptr;
        }
        return false;
    };
    check(refuses_hip("unported_model.tqfn"), "builtin_hip refuses unported .tqfn models cleanly");

    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_hip_dev_reg_" + std::to_string(tqllm::os::process_id()));
    struct DirCleanup {
        std::filesystem::path p;
        ~DirCleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    } cleanup{dir};
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    const auto qwen_gguf = dir / "unported_qwen3.gguf";
    write_minimal_arch_gguf(qwen_gguf, "qwen3");
    check(refuses_hip(qwen_gguf.string()), "builtin_hip refuses unported .gguf models cleanly");

    const auto ds41_gguf = dir / "synth_ds41.gguf";
    write_minimal_arch_gguf(ds41_gguf, "deepseek41");
    const tqllm::EngineEntry * ds_ent = tqllm::find_engine(ds41_gguf.string());
    check(ds_ent && ds_ent->name == "deepseek41",
          "builtin_hip matches deepseek41 .gguf in engine registry");

    bool missing_threw = false;
    try {
        (void) tqllm::find_engine((dir / "does_not_exist.gguf").string());
    } catch (const std::runtime_error &) {
        missing_threw = true;
    }
    check(missing_threw, "find_engine reports missing .gguf cleanly");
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

    // cudaMallocAsync / cudaFreeAsync: ROCm 7.1 gfx1201 sync-interleave regression, capture invalidation,
    // invalidated-stream status reset on cudaStreamEndCapture, and sibling-capture preservation.
    bool interleave_ok = true;
    for (int iter = 0; iter < 25 && interleave_ok; ++iter) {
        void * sync_p = nullptr;
        void * async_p = nullptr;
        if (cudaMalloc(&sync_p, 65536) != cudaSuccess || !sync_p) { interleave_ok = false; break; }
        if (cudaMallocAsync(&async_p, 131072, nullptr) != cudaSuccess || !async_p) {
            (void) cudaFree(sync_p);
            interleave_ok = false;
            break;
        }
        interleave_ok = cudaMemsetAsync(async_p, iter & 255, 131072, nullptr) == cudaSuccess &&
                        cudaFreeAsync(async_p, nullptr) == cudaSuccess &&
                        cudaFree(sync_p) == cudaSuccess;
    }
    check(interleave_ok, "shim cudaMallocAsync/cudaFreeAsync survives 25 interleaved hipMalloc cycles");

    // Explicit cudaStreamLegacy sentinel must not crash in hipStreamGetDevice.
    void * leg_p = nullptr;
    bool legacy_ok = cudaMallocAsync(&leg_p, 512, cudaStreamLegacy) == cudaSuccess && leg_p != nullptr &&
                     cudaMemsetAsync(leg_p, 0x5A, 512, cudaStreamLegacy) == cudaSuccess &&
                     cudaFreeAsync(leg_p, cudaStreamLegacy) == cudaSuccess;
    check(legacy_ok, "shim cudaMallocAsync/cudaFreeAsync works on explicit cudaStreamLegacy");

    auto check_capture_invalidates = [&](cudaStream_t cap_s, bool test_free) {
        void * pre = nullptr;
        if (test_free && (cudaMalloc(&pre, 256) != cudaSuccess || !pre)) return false;
        bool pass = cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        if (pass) {
            // Record a real node before invalidating so non-empty capture reset is verified.
            pass = cudaMemsetAsync(d_dst.p, 1, sizeof(int), cap_s) == cudaSuccess;
            cudaError_t e1 = cudaSuccess, e2 = cudaSuccess, l1 = cudaSuccess, l2 = cudaSuccess;
            if (!test_free) {
                void * p1 = reinterpret_cast<void *>(uintptr_t(0x1u));
                e1 = cudaMallocAsync(&p1, 1024, cap_s);
                l1 = cudaGetLastError();
                void * p2 = reinterpret_cast<void *>(uintptr_t(0x1u));
                e2 = cudaMallocAsync(&p2, 1024, cap_s);
                l2 = cudaGetLastError();
                pass = pass && (p1 == nullptr && p2 == nullptr);
            } else {
                e1 = cudaFreeAsync(pre, cap_s);
                l1 = cudaGetLastError();
                e2 = cudaFreeAsync(pre, cap_s);
                l2 = cudaGetLastError();
            }
            cudaGraph_t out_g = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
            const cudaError_t ee = cudaStreamEndCapture(cap_s, &out_g);
            const cudaError_t le = cudaGetLastError();
            cudaStreamCaptureStatus st_after = cudaStreamCaptureStatusActive;
            const cudaError_t qe = cudaStreamIsCapturing(cap_s, &st_after);
            const cudaError_t em = cudaMemsetAsync(d_dst.p, 2, sizeof(int), cap_s);
            const cudaError_t es = cudaStreamSynchronize(cap_s);
            pass = pass && e1 == cudaErrorStreamCaptureUnsupported && l1 == cudaErrorStreamCaptureUnsupported &&
                   e2 == cudaErrorStreamCaptureInvalidated && l2 == cudaErrorStreamCaptureInvalidated &&
                   ee == cudaErrorStreamCaptureInvalidated && le == cudaErrorStreamCaptureInvalidated &&
                   out_g == nullptr && qe == cudaSuccess && st_after == cudaStreamCaptureStatusNone &&
                   em == cudaSuccess && es == cudaSuccess;
        }
        if (pre && cudaFree(pre) != cudaSuccess) {
            (void) cudaGetLastError();
            pass = false;
        }
        return pass;
    };
    check(check_capture_invalidates(stream, false), "shim cudaMallocAsync invalidates explicit capture and resets stream");
    check(check_capture_invalidates(stream, true), "shim cudaFreeAsync invalidates explicit capture without freeing ptr");
    check(check_capture_invalidates(nullptr, false), "shim cudaMallocAsync invalidates PTDS capture and resets stream");

    // Sibling capture on `stream` must survive cudaMallocAsync/cudaFreeAsync on an independent stream.
    cudaStream_t sibling = nullptr;
    bool sib_ok = cudaStreamCreateWithFlags(&sibling, cudaStreamNonBlocking) == cudaSuccess;
    if (sib_ok) {
        sib_ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        void * sib_p = nullptr;
        if (sib_ok) sib_ok = cudaMallocAsync(&sib_p, 512, sibling) == cudaSuccess && sib_p != nullptr;
        if (sib_p) sib_ok = (cudaFreeAsync(sib_p, sibling) == cudaSuccess) && sib_ok;
        cudaGraph_t sib_g = nullptr;
        const cudaError_t ee = cudaStreamEndCapture(stream, &sib_g);
        sib_ok = sib_ok && ee == cudaSuccess && sib_g != nullptr;
        if (sib_g) (void) cudaGraphDestroy(sib_g);
        (void) cudaStreamDestroy(sibling);
    }
    check(sib_ok, "shim cudaMallocAsync/cudaFreeAsync on sibling stream preserves active capture");

    // Forked-capture invalidation propagation (both joined and unjoined forks with captured work on child + sibling
    // child2, while an independent capture `ind` remains alive in parallel): ending origin must return 901 with null
    // graph and leave every forked stream reusable for both eager work and subsequent forked recapture.
    auto check_fork_invalidates = [&](bool joined, bool test_free) {
        cudaStream_t orig = nullptr, c1 = nullptr, c2 = nullptr, ind = nullptr;
        cudaEvent_t fork_ev = nullptr, join1 = nullptr, join2 = nullptr;
        void * pre = nullptr;
        bool ok_f = cudaStreamCreateWithFlags(&orig, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&c1, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&c2, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&ind, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&join1, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&join2, cudaEventDisableTiming) == cudaSuccess &&
                    (!test_free || (cudaMalloc(&pre, 256) == cudaSuccess && pre != nullptr));
        if (ok_f) {
            ok_f = cudaStreamBeginCapture(ind, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                   cudaMemsetAsync(d_src.p, 3, sizeof(int), ind) == cudaSuccess &&
                   cudaStreamBeginCapture(orig, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                   cudaEventRecord(fork_ev, orig) == cudaSuccess &&
                   cudaStreamWaitEvent(c1, fork_ev, 0) == cudaSuccess &&
                   cudaStreamWaitEvent(c2, fork_ev, 0) == cudaSuccess &&
                   cudaMemsetAsync(d_dst.p, 4, sizeof(int), c1) == cudaSuccess &&
                   cudaMemsetAsync(d_dst.p, 5, sizeof(int), c2) == cudaSuccess;
            if (ok_f && joined) {
                // Establish real captured join dependencies BEFORE invalidation so the already-joined fork is tested.
                ok_f = cudaEventRecord(join1, c1) == cudaSuccess &&
                       cudaStreamWaitEvent(orig, join1, 0) == cudaSuccess &&
                       cudaEventRecord(join2, c2) == cudaSuccess &&
                       cudaStreamWaitEvent(orig, join2, 0) == cudaSuccess;
            }
            cudaError_t e_child = cudaSuccess, l_child = cudaSuccess;
            if (ok_f) {
                if (!test_free) {
                    void * p = reinterpret_cast<void *>(uintptr_t(0x1u));
                    e_child = cudaMallocAsync(&p, 1024, c1);
                    l_child = cudaGetLastError();
                    ok_f = (p == nullptr);
                } else {
                    e_child = cudaFreeAsync(pre, c1);
                    l_child = cudaGetLastError();
                }
            }
            // Origin must now already report Invalidated on a follow-up op.
            void * p_orig = reinterpret_cast<void *>(uintptr_t(0x1u));
            const cudaError_t e_orig_op = cudaMallocAsync(&p_orig, 1024, orig);
            const cudaError_t l_orig_op = cudaGetLastError();
            cudaGraph_t g_orig = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
            const cudaError_t ee_orig = cudaStreamEndCapture(orig, &g_orig);
            const cudaError_t le_orig = cudaGetLastError();
            cudaGraph_t g_ind = nullptr;
            const cudaError_t ee_ind = cudaStreamEndCapture(ind, &g_ind);
            if (g_ind) (void) cudaGraphDestroy(g_ind);

            // All three forked streams must be reset to None, execute eager work, and recapture cleanly.
            cudaStreamCaptureStatus so = cudaStreamCaptureStatusActive;
            cudaStreamCaptureStatus s1 = cudaStreamCaptureStatusActive;
            cudaStreamCaptureStatus s2 = cudaStreamCaptureStatusActive;
            const bool reset_ok =
                cudaStreamIsCapturing(orig, &so) == cudaSuccess && so == cudaStreamCaptureStatusNone &&
                cudaStreamIsCapturing(c1, &s1) == cudaSuccess && s1 == cudaStreamCaptureStatusNone &&
                cudaStreamIsCapturing(c2, &s2) == cudaSuccess && s2 == cudaStreamCaptureStatusNone &&
                cudaMemsetAsync(d_dst.p, 6, sizeof(int), orig) == cudaSuccess &&
                cudaMemsetAsync(d_dst.p, 7, sizeof(int), c1) == cudaSuccess &&
                cudaMemsetAsync(d_dst.p, 8, sizeof(int), c2) == cudaSuccess &&
                cudaStreamSynchronize(orig) == cudaSuccess &&
                cudaStreamSynchronize(c1) == cudaSuccess &&
                cudaStreamSynchronize(c2) == cudaSuccess;

            cudaGraph_t g_recap = nullptr;
            const bool recap_ok =
                cudaStreamBeginCapture(orig, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                cudaEventRecord(fork_ev, orig) == cudaSuccess &&
                cudaStreamWaitEvent(c1, fork_ev, 0) == cudaSuccess &&
                cudaStreamWaitEvent(c2, fork_ev, 0) == cudaSuccess &&
                cudaMemsetAsync(d_dst.p, 9, sizeof(int), c1) == cudaSuccess &&
                cudaMemsetAsync(d_dst.p, 10, sizeof(int), c2) == cudaSuccess &&
                cudaEventRecord(join1, c1) == cudaSuccess &&
                cudaEventRecord(join2, c2) == cudaSuccess &&
                cudaStreamWaitEvent(orig, join1, 0) == cudaSuccess &&
                cudaStreamWaitEvent(orig, join2, 0) == cudaSuccess &&
                cudaStreamEndCapture(orig, &g_recap) == cudaSuccess && g_recap != nullptr;
            if (g_recap) (void) cudaGraphDestroy(g_recap);

            ok_f = ok_f && e_child == cudaErrorStreamCaptureUnsupported && l_child == cudaErrorStreamCaptureUnsupported &&
                   e_orig_op == cudaErrorStreamCaptureInvalidated && l_orig_op == cudaErrorStreamCaptureInvalidated &&
                   p_orig == nullptr && ee_orig == cudaErrorStreamCaptureInvalidated &&
                   le_orig == cudaErrorStreamCaptureInvalidated && g_orig == nullptr &&
                   ee_ind == cudaSuccess && g_ind != nullptr && reset_ok && recap_ok;
        }
        if (pre && cudaFree(pre) != cudaSuccess) {
            (void) cudaGetLastError();
            ok_f = false;
        }
        if (fork_ev) (void) cudaEventDestroy(fork_ev);
        if (join1) (void) cudaEventDestroy(join1);
        if (join2) (void) cudaEventDestroy(join2);
        if (orig) (void) cudaStreamDestroy(orig);
        if (c1) (void) cudaStreamDestroy(c1);
        if (c2) (void) cudaStreamDestroy(c2);
        if (ind) (void) cudaStreamDestroy(ind);
        return ok_f;
    };
    check(check_fork_invalidates(true, false), "shim joined fork cudaMallocAsync invalidates origin and resets streams");
    check(check_fork_invalidates(false, false), "shim unjoined fork cudaMallocAsync invalidates origin and resets streams");
    check(check_fork_invalidates(false, true), "shim unjoined fork cudaFreeAsync invalidates origin without freeing ptr");

    // Pre-invalidated joined child (raw cudaStreamQuery(child) before cudaMallocAsync(child)) must still propagate
    // invalidation to origin so ending origin returns 901 with null graph.
    {
        cudaStream_t orig = nullptr, c1 = nullptr, c2 = nullptr;
        cudaEvent_t ev = nullptr, j1 = nullptr, j2 = nullptr;
        bool ok_p = cudaStreamCreateWithFlags(&orig, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&c1, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&c2, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&j1, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&j2, cudaEventDisableTiming) == cudaSuccess;
        if (ok_p) {
            ok_p = cudaStreamBeginCapture(orig, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                   cudaEventRecord(ev, orig) == cudaSuccess &&
                   cudaStreamWaitEvent(c1, ev, 0) == cudaSuccess &&
                   cudaStreamWaitEvent(c2, ev, 0) == cudaSuccess &&
                   cudaMemsetAsync(d_dst.p, 11, sizeof(int), c1) == cudaSuccess &&
                   cudaMemsetAsync(d_dst.p, 12, sizeof(int), c2) == cudaSuccess &&
                   cudaEventRecord(j1, c1) == cudaSuccess &&
                   cudaStreamWaitEvent(orig, j1, 0) == cudaSuccess &&
                   cudaEventRecord(j2, c2) == cudaSuccess &&
                   cudaStreamWaitEvent(orig, j2, 0) == cudaSuccess;
            const cudaError_t eq = cudaStreamQuery(c1);
            (void) cudaGetLastError();
            void * p = reinterpret_cast<void *>(uintptr_t(0x1u));
            const cudaError_t em = cudaMallocAsync(&p, 256, c1);
            const cudaError_t lm = cudaGetLastError();
            cudaGraph_t go = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
            const cudaError_t ee = cudaStreamEndCapture(orig, &go);
            const cudaError_t le = cudaGetLastError();
            cudaStreamCaptureStatus so = cudaStreamCaptureStatusActive, s1 = cudaStreamCaptureStatusActive,
                                    s2 = cudaStreamCaptureStatusActive;
            ok_p = ok_p && eq == cudaErrorStreamCaptureUnsupported &&
                   em == cudaErrorStreamCaptureInvalidated && lm == cudaErrorStreamCaptureInvalidated && p == nullptr &&
                   ee == cudaErrorStreamCaptureInvalidated && le == cudaErrorStreamCaptureInvalidated && go == nullptr &&
                   cudaStreamIsCapturing(orig, &so) == cudaSuccess && so == cudaStreamCaptureStatusNone &&
                   cudaStreamIsCapturing(c1, &s1) == cudaSuccess && s1 == cudaStreamCaptureStatusNone &&
                   cudaStreamIsCapturing(c2, &s2) == cudaSuccess && s2 == cudaStreamCaptureStatusNone;
        }
        if (ev) (void) cudaEventDestroy(ev);
        if (j1) (void) cudaEventDestroy(j1);
        if (j2) (void) cudaEventDestroy(j2);
        if (orig) (void) cudaStreamDestroy(orig);
        if (c1) (void) cudaStreamDestroy(c1);
        if (c2) (void) cudaStreamDestroy(c2);
        check(ok_p, "shim already-invalidated joined child propagates invalidation to origin");
    }

    // Destroying an already-invalidated joined child must latch invalidation on the origin (not lose it),
    // and calling cudaMallocAsync on origin or sibling after raw cudaStreamQuery(child) must return 901.
    for (int mode = 0; mode < 2; ++mode) {
        cudaStream_t orig = nullptr, c1 = nullptr, c2 = nullptr;
        cudaEvent_t ev = nullptr, j1 = nullptr, j2 = nullptr;
        bool ok_m = cudaStreamCreateWithFlags(&orig, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&c1, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&c2, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&j1, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&j2, cudaEventDisableTiming) == cudaSuccess;
        if (ok_m) {
            ok_m = cudaStreamBeginCapture(orig, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                   cudaEventRecord(ev, orig) == cudaSuccess &&
                   cudaStreamWaitEvent(c1, ev, 0) == cudaSuccess &&
                   cudaStreamWaitEvent(c2, ev, 0) == cudaSuccess &&
                   cudaMemsetAsync(d_dst.p, 21, sizeof(int), c1) == cudaSuccess &&
                   cudaMemsetAsync(d_dst.p, 22, sizeof(int), c2) == cudaSuccess &&
                   cudaEventRecord(j1, c1) == cudaSuccess &&
                   cudaStreamWaitEvent(orig, j1, 0) == cudaSuccess &&
                   cudaEventRecord(j2, c2) == cudaSuccess &&
                   cudaStreamWaitEvent(orig, j2, 0) == cudaSuccess;
            const cudaError_t eq = cudaStreamQuery(c1);
            (void) cudaGetLastError();
            if (mode == 0) {
                // Mode 0: destroy invalidated child c1, then end origin directly -> must return 901 + null graph.
                const cudaError_t dc = cudaStreamDestroy(c1);
                c1 = nullptr;
                const cudaError_t dl = cudaGetLastError();
                cudaGraph_t go = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
                const cudaError_t ee = cudaStreamEndCapture(orig, &go);
                const cudaError_t le = cudaGetLastError();
                cudaStreamCaptureStatus so = cudaStreamCaptureStatusActive, s2 = cudaStreamCaptureStatusActive;
                ok_m = ok_m && eq == cudaErrorStreamCaptureUnsupported && dc == cudaSuccess && dl == cudaSuccess &&
                       ee == cudaErrorStreamCaptureInvalidated && le == cudaErrorStreamCaptureInvalidated &&
                       go == nullptr &&
                       cudaStreamIsCapturing(orig, &so) == cudaSuccess && so == cudaStreamCaptureStatusNone &&
                       cudaStreamIsCapturing(c2, &s2) == cudaSuccess && s2 == cudaStreamCaptureStatusNone;
            } else {
                // Mode 1: after raw cudaStreamQuery(c1), cudaMallocAsync on sibling c2 AND origin must return 901.
                void * p2 = reinterpret_cast<void *>(uintptr_t(0x1u));
                const cudaError_t e2 = cudaMallocAsync(&p2, 256, c2);
                const cudaError_t l2 = cudaGetLastError();
                void * po = reinterpret_cast<void *>(uintptr_t(0x1u));
                const cudaError_t eo = cudaMallocAsync(&po, 256, orig);
                const cudaError_t lo = cudaGetLastError();
                cudaGraph_t go = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
                const cudaError_t ee = cudaStreamEndCapture(orig, &go);
                const cudaError_t le = cudaGetLastError();
                ok_m = ok_m && eq == cudaErrorStreamCaptureUnsupported &&
                       e2 == cudaErrorStreamCaptureInvalidated && l2 == cudaErrorStreamCaptureInvalidated && p2 == nullptr &&
                       eo == cudaErrorStreamCaptureInvalidated && lo == cudaErrorStreamCaptureInvalidated && po == nullptr &&
                       ee == cudaErrorStreamCaptureInvalidated && le == cudaErrorStreamCaptureInvalidated && go == nullptr;
            }
        }
        if (ev) (void) cudaEventDestroy(ev);
        if (j1) (void) cudaEventDestroy(j1);
        if (j2) (void) cudaEventDestroy(j2);
        if (orig) (void) cudaStreamDestroy(orig);
        if (c1) (void) cudaStreamDestroy(c1);
        if (c2) (void) cudaStreamDestroy(c2);
        check(ok_m, mode == 0
                        ? "shim destroying invalidated child latches invalidation for origin end"
                        : "shim sibling/origin alloc after raw child invalidation returns 901");
    }

    // Destroying an intermediate stream `mid` in origin -> mid -> leaf after raw cudaStreamQuery(leaf) must latch
    // group invalidation before HIP resets `leaf`, so ending `origin` still returns 901 with null graph.
    {
        cudaStream_t orig = nullptr, mid = nullptr, leaf = nullptr;
        cudaEvent_t e1 = nullptr, e2 = nullptr, j1 = nullptr, j2 = nullptr;
        bool ok_chain = cudaStreamCreateWithFlags(&orig, cudaStreamNonBlocking) == cudaSuccess &&
                        cudaStreamCreateWithFlags(&mid, cudaStreamNonBlocking) == cudaSuccess &&
                        cudaStreamCreateWithFlags(&leaf, cudaStreamNonBlocking) == cudaSuccess &&
                        cudaEventCreateWithFlags(&e1, cudaEventDisableTiming) == cudaSuccess &&
                        cudaEventCreateWithFlags(&e2, cudaEventDisableTiming) == cudaSuccess &&
                        cudaEventCreateWithFlags(&j1, cudaEventDisableTiming) == cudaSuccess &&
                        cudaEventCreateWithFlags(&j2, cudaEventDisableTiming) == cudaSuccess;
        if (ok_chain) {
            ok_chain = cudaStreamBeginCapture(orig, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                       cudaEventRecord(e1, orig) == cudaSuccess &&
                       cudaStreamWaitEvent(mid, e1, 0) == cudaSuccess &&
                       cudaMemsetAsync(d_dst.p, 31, sizeof(int), mid) == cudaSuccess &&
                       cudaEventRecord(e2, mid) == cudaSuccess &&
                       cudaStreamWaitEvent(leaf, e2, 0) == cudaSuccess &&
                       cudaMemsetAsync(d_dst.p, 32, sizeof(int), leaf) == cudaSuccess &&
                       cudaEventRecord(j1, leaf) == cudaSuccess &&
                       cudaStreamWaitEvent(mid, j1, 0) == cudaSuccess &&
                       cudaEventRecord(j2, mid) == cudaSuccess &&
                       cudaStreamWaitEvent(orig, j2, 0) == cudaSuccess;
            const cudaError_t eq = cudaStreamQuery(leaf);
            (void) cudaGetLastError();
            const cudaError_t dm = cudaStreamDestroy(mid);
            mid = nullptr;
            const cudaError_t dl = cudaGetLastError();
            cudaGraph_t go = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
            const cudaError_t ee = cudaStreamEndCapture(orig, &go);
            const cudaError_t le = cudaGetLastError();
            cudaStreamCaptureStatus so = cudaStreamCaptureStatusActive, sl = cudaStreamCaptureStatusActive;
            ok_chain = ok_chain && eq == cudaErrorStreamCaptureUnsupported && dm == cudaSuccess && dl == cudaSuccess &&
                       ee == cudaErrorStreamCaptureInvalidated && le == cudaErrorStreamCaptureInvalidated &&
                       go == nullptr &&
                       cudaStreamIsCapturing(orig, &so) == cudaSuccess && so == cudaStreamCaptureStatusNone &&
                       cudaStreamIsCapturing(leaf, &sl) == cudaSuccess && sl == cudaStreamCaptureStatusNone;
        }
        if (e1) (void) cudaEventDestroy(e1);
        if (e2) (void) cudaEventDestroy(e2);
        if (j1) (void) cudaEventDestroy(j1);
        if (j2) (void) cudaEventDestroy(j2);
        if (orig) (void) cudaStreamDestroy(orig);
        if (mid) (void) cudaStreamDestroy(mid);
        if (leaf) (void) cudaStreamDestroy(leaf);
        check(ok_chain, "shim destroying intermediate stream latches leaf invalidation for origin end");
    }

    // Failed cudaStreamDestroy(nullptr) must not erase a live PTDS capture origin.
    {
        cudaStream_t child = nullptr;
        cudaEvent_t ev = nullptr;
        bool ok_d = cudaStreamCreateWithFlags(&child, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
        if (ok_d) {
            ok_d = cudaStreamBeginCapture(nullptr, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                   cudaEventRecord(ev, nullptr) == cudaSuccess &&
                   cudaStreamWaitEvent(child, ev, 0) == cudaSuccess &&
                   cudaMemsetAsync(d_dst.p, 13, sizeof(int), child) == cudaSuccess;
            const cudaError_t de = cudaStreamDestroy(nullptr);
            (void) cudaGetLastError();
            void * p = reinterpret_cast<void *>(uintptr_t(0x1u));
            const cudaError_t em = cudaMallocAsync(&p, 256, child);
            (void) cudaGetLastError();
            cudaGraph_t gp = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
            const cudaError_t ee = cudaStreamEndCapture(nullptr, &gp);
            const cudaError_t le = cudaGetLastError();
            ok_d = ok_d && de != cudaSuccess && em == cudaErrorStreamCaptureUnsupported && p == nullptr &&
                   ee == cudaErrorStreamCaptureInvalidated && le == cudaErrorStreamCaptureInvalidated && gp == nullptr;
        }
        if (ev) (void) cudaEventDestroy(ev);
        if (child) (void) cudaStreamDestroy(child);
        check(ok_d, "shim failed cudaStreamDestroy(nullptr) preserves live PTDS capture tracking");
    }

    // Distinct capture ID isolation: stale child re-entered as an independent Global capture must not be invalidated
    // or reset when the earlier origin is invalidated and ended.
    {
        cudaStream_t orig = nullptr, mid = nullptr, leaf = nullptr;
        cudaEvent_t e1 = nullptr, e2 = nullptr;
        bool ok_iso = cudaStreamCreateWithFlags(&orig, cudaStreamNonBlocking) == cudaSuccess &&
                      cudaStreamCreateWithFlags(&mid, cudaStreamNonBlocking) == cudaSuccess &&
                      cudaStreamCreateWithFlags(&leaf, cudaStreamNonBlocking) == cudaSuccess &&
                      cudaEventCreateWithFlags(&e1, cudaEventDisableTiming) == cudaSuccess &&
                      cudaEventCreateWithFlags(&e2, cudaEventDisableTiming) == cudaSuccess;
        if (ok_iso) {
            ok_iso = cudaStreamBeginCapture(orig, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                     cudaEventRecord(e1, orig) == cudaSuccess &&
                     cudaStreamWaitEvent(mid, e1, 0) == cudaSuccess &&
                     cudaEventRecord(e2, mid) == cudaSuccess &&
                     cudaStreamWaitEvent(leaf, e2, 0) == cudaSuccess;
            // End/reset leaf via a fresh stream or direct Global capture if leaf became idle after mid destroy.
            const cudaError_t dmid = cudaStreamDestroy(mid);
            mid = nullptr;
            (void) cudaGetLastError();
            cudaStreamCaptureStatus st_leaf = cudaStreamCaptureStatusNone;
            (void) cudaStreamIsCapturing(leaf, &st_leaf);
            if (st_leaf != cudaStreamCaptureStatusNone) {
                (void) cudaStreamQuery(leaf);
                (void) cudaGetLastError();
                cudaGraph_t tmp_g = nullptr;
                (void) cudaStreamEndCapture(leaf, &tmp_g);
                if (tmp_g) (void) cudaGraphDestroy(tmp_g);
                (void) cudaGetLastError();
            }
            // Start an independent Global capture on `leaf` (new distinct capture ID).
            ok_iso = ok_iso && dmid == cudaSuccess &&
                     cudaStreamBeginCapture(leaf, cudaStreamCaptureModeGlobal) == cudaSuccess &&
                     cudaMemsetAsync(d_src.p, 14, sizeof(int), leaf) == cudaSuccess;
            // Invalidate and end `orig`; `leaf`'s distinct Global capture must remain completely untouched.
            void * p = reinterpret_cast<void *>(uintptr_t(0x1u));
            const cudaError_t em = cudaMallocAsync(&p, 256, orig);
            (void) cudaGetLastError();
            cudaGraph_t go = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
            const cudaError_t eo = cudaStreamEndCapture(orig, &go);
            (void) cudaGetLastError();
            cudaGraph_t gl = nullptr;
            const cudaError_t el = cudaStreamEndCapture(leaf, &gl);
            if (gl) (void) cudaGraphDestroy(gl);
            ok_iso = ok_iso && em == cudaErrorStreamCaptureUnsupported && p == nullptr &&
                     eo == cudaErrorStreamCaptureInvalidated && go == nullptr &&
                     el == cudaSuccess && gl != nullptr;
        }
        if (e1) (void) cudaEventDestroy(e1);
        if (e2) (void) cudaEventDestroy(e2);
        if (orig) (void) cudaStreamDestroy(orig);
        if (mid) (void) cudaStreamDestroy(mid);
        if (leaf) (void) cudaStreamDestroy(leaf);
        check(ok_iso, "shim distinct capture IDs remain isolated across stale child reuse");
    }

    // Overflow (>16 concurrent capture origins and >16 forked children) must never silently drop tracking.
    {
        constexpr int kMany = 18;
        std::vector<cudaStream_t> origins(kMany, nullptr), children(kMany, nullptr);
        cudaEvent_t ev = nullptr;
        bool ok_ov = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
        for (int i = 0; i < kMany && ok_ov; ++i) {
            ok_ov = cudaStreamCreateWithFlags(&origins[size_t(i)], cudaStreamNonBlocking) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&children[size_t(i)], cudaStreamNonBlocking) == cudaSuccess;
        }
        // A) 18 concurrent origins; invalidate child forked from the 18th origin.
        if (ok_ov) {
            for (int i = 0; i < kMany && ok_ov; ++i) {
                ok_ov = cudaStreamBeginCapture(origins[size_t(i)], cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                        cudaMemsetAsync(d_src.p, i, sizeof(int), origins[size_t(i)]) == cudaSuccess;
            }
            ok_ov = ok_ov && cudaEventRecord(ev, origins[kMany - 1]) == cudaSuccess &&
                    cudaStreamWaitEvent(children[0], ev, 0) == cudaSuccess;
            void * p = reinterpret_cast<void *>(uintptr_t(0x1u));
            const cudaError_t em = cudaMallocAsync(&p, 256, children[0]);
            (void) cudaGetLastError();
            cudaGraph_t g_last = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
            const cudaError_t e_last = cudaStreamEndCapture(origins[kMany - 1], &g_last);
            (void) cudaGetLastError();
            ok_ov = ok_ov && em == cudaErrorStreamCaptureUnsupported && p == nullptr &&
                    e_last == cudaErrorStreamCaptureInvalidated && g_last == nullptr;
            for (int i = 0; i < kMany - 1; ++i) {
                cudaGraph_t gi = nullptr;
                const cudaError_t ei = cudaStreamEndCapture(origins[size_t(i)], &gi);
                if (gi) (void) cudaGraphDestroy(gi);
                ok_ov = ok_ov && ei == cudaSuccess && gi != nullptr;
            }
        }
        // B) 18 forked children from one origin; invalidate child[0], assert child[17] rejects memset & all reset.
        if (ok_ov) {
            ok_ov = cudaStreamBeginCapture(origins[0], cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                    cudaEventRecord(ev, origins[0]) == cudaSuccess;
            for (int i = 0; i < kMany && ok_ov; ++i) {
                ok_ov = cudaStreamWaitEvent(children[size_t(i)], ev, 0) == cudaSuccess;
            }
            void * p = reinterpret_cast<void *>(uintptr_t(0x1u));
            const cudaError_t em = cudaMallocAsync(&p, 256, children[0]);
            (void) cudaGetLastError();
            const cudaError_t e17 = cudaMemsetAsync(d_dst.p, 17, sizeof(int), children[kMany - 1]);
            (void) cudaGetLastError();
            cudaGraph_t g0 = reinterpret_cast<cudaGraph_t>(uintptr_t(0xdeadbeefu));
            const cudaError_t eo = cudaStreamEndCapture(origins[0], &g0);
            (void) cudaGetLastError();
            ok_ov = ok_ov && em == cudaErrorStreamCaptureUnsupported && p == nullptr &&
                    e17 == cudaErrorStreamCaptureInvalidated &&
                    eo == cudaErrorStreamCaptureInvalidated && g0 == nullptr;
            for (int i = 0; i < kMany && ok_ov; ++i) {
                cudaStreamCaptureStatus st = cudaStreamCaptureStatusActive;
                ok_ov = cudaStreamIsCapturing(children[size_t(i)], &st) == cudaSuccess &&
                        st == cudaStreamCaptureStatusNone;
            }
        }
        if (ev) (void) cudaEventDestroy(ev);
        for (int i = 0; i < kMany; ++i) {
            if (origins[size_t(i)]) (void) cudaStreamDestroy(origins[size_t(i)]);
            if (children[size_t(i)]) (void) cudaStreamDestroy(children[size_t(i)]);
        }
        check(ok_ov, "shim capture tracking handles >16 concurrent origins and >16 forked children");
    }
}

__global__ void wmma_primitives_kernel(
    const int8_t * __restrict__ a_i8, const int8_t * __restrict__ b_i8, int * __restrict__ c_i32,
    const uint16_t * __restrict__ a_f16, const uint16_t * __restrict__ b_f16, float * __restrict__ c_f16,
    const float * __restrict__ a_bf_f32, const uint16_t * __restrict__ b_bf_rm, float * __restrict__ c_bf16,
    const float * __restrict__ a_f32_pair, const uint16_t * __restrict__ b_f16_rm, float * __restrict__ c_f16_pair) {
    using namespace tqllm_hip::wmma;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const int r = out_b_idx(lane);

    // 1. INT8 16x16x32 using 8-byte-aligned padded stride (10 uint32s = 40 B/row, 0% bank conflicts) + wave_lds_barrier
    alignas(16) __shared__ uint32_t s_ai8[16][10];
    alignas(16) __shared__ uint32_t s_bi8[16][10];
    {
        const int row = int(lane >> 1);
        const int seg = int(lane & 1u);
        const uint4 av = *reinterpret_cast<const uint4 *>(a_i8 + row * 32 + seg * 16);
        const uint4 bv = *reinterpret_cast<const uint4 *>(b_i8 + row * 32 + seg * 16);
        *reinterpret_cast<uint2 *>(&s_ai8[row][seg * 4 + 0]) = make_uint2(av.x, av.y);
        *reinterpret_cast<uint2 *>(&s_ai8[row][seg * 4 + 2]) = make_uint2(av.z, av.w);
        *reinterpret_cast<uint2 *>(&s_bi8[row][seg * 4 + 0]) = make_uint2(bv.x, bv.y);
        *reinterpret_cast<uint2 *>(&s_bi8[row][seg * 4 + 2]) = make_uint2(bv.z, bv.w);
    }
    wave_lds_barrier();
    I32Acc acc_i = zero_i32();
#pragma unroll
    for (int seg = 0; seg < 2; ++seg) {
        const I8Frag fa = load_i8_frag_seg4(&s_ai8[r][seg * 4], lane);
        const I8Frag fb = load_i8_frag_seg4(&s_bi8[r][seg * 4], lane);
        acc_i = mma_i8(fa, fb, acc_i);
    }
#pragma unroll
    for (int i = 0; i < kAccRegs; ++i) {
        c_i32[out_a_idx(lane, i) * 16 + r] = acc_i[i];
    }

    // 2. FP16 16x16x32 using 16-byte-aligned padded stride (40 halfs = 80 B/row, 0% bank conflicts)
    alignas(16) __shared__ uint16_t s_af16[16][40];
    alignas(16) __shared__ uint16_t s_bf16[16][40];
    for (int idx = int(lane); idx < 16 * 4; idx += 32) {
        const int row = idx >> 2;
        const int q = idx & 3;
        *reinterpret_cast<uint4 *>(&s_af16[row][q << 3]) = *reinterpret_cast<const uint4 *>(a_f16 + row * 32 + (q << 3));
        *reinterpret_cast<uint4 *>(&s_bf16[row][q << 3]) = *reinterpret_cast<const uint4 *>(b_f16 + row * 32 + (q << 3));
    }
    wave_lds_barrier();
    F32Acc acc_h = zero_f32();
#pragma unroll
    for (int k0 = 0; k0 < 32; k0 += 16) {
        const F16Frag fa = load_f16_frag_row(&s_af16[r][k0], lane);
        const F16Frag fb = load_f16_frag_row(&s_bf16[r][k0], lane);
        acc_h = mma_f16(fa, fb, acc_h);
    }
#pragma unroll
    for (int i = 0; i < kAccRegs; ++i) {
        c_f16[out_a_idx(lane, i) * 16 + r] = acc_h[i];
    }

    // 3. BF16 16x16x32: A converted directly from FP32 (load_bf16_frag_from_f32<true>), B loaded transposed from
    //    row-major [32][24] LDS (kStride=24 -> 24 % 16 == 8) via load_bf16_frag_col<24> -> C = A @ B.
    alignas(16) __shared__ uint16_t s_bbf[32][24];
    for (int idx = int(lane); idx < 32 * 2; idx += 32) {
        const int row = idx >> 1;
        const int q = idx & 1;
        *reinterpret_cast<uint4 *>(&s_bbf[row][q << 3]) = *reinterpret_cast<const uint4 *>(b_bf_rm + row * 16 + (q << 3));
    }
    wave_lds_barrier();
    F32Acc acc_b = zero_f32();
#pragma unroll
    for (int k0 = 0; k0 < 32; k0 += 16) {
        const BF16Frag fa = load_bf16_frag_from_f32<true>(a_bf_f32 + r * 32 + k0, lane, 0.5f);
        const BF16Frag fb = load_bf16_frag_col<24>(&s_bbf[k0][0], lane);
        acc_b = mma_bf16(fa, fb, acc_b);
    }
#pragma unroll
    for (int i = 0; i < kAccRegs; ++i) {
        c_bf16[out_a_idx(lane, i) * 16 + r] = acc_b[i];
    }

    // 4. FP16 16x16x32: A residual-split from FP32 (load_f16_frag_pair_from_f32), B transposed from
    //    row-major [32][24] LDS via load_f16_frag_col<24> -> high-precision C = (A_hi + A_lo) @ B.
    alignas(16) __shared__ uint16_t s_bf16_rm[32][24];
    for (int idx = int(lane); idx < 32 * 2; idx += 32) {
        const int row = idx >> 1;
        const int q = idx & 1;
        *reinterpret_cast<uint4 *>(&s_bf16_rm[row][q << 3]) = *reinterpret_cast<const uint4 *>(b_f16_rm + row * 16 + (q << 3));
    }
    wave_lds_barrier();
    F32Acc acc_hp = zero_f32();
#pragma unroll
    for (int k0 = 0; k0 < 32; k0 += 16) {
        F16Frag fa_hi, fa_lo;
        load_f16_frag_pair_from_f32(a_f32_pair + r * 32 + k0, lane, fa_hi, fa_lo);
        const F16Frag fb = load_f16_frag_col<24>(&s_bf16_rm[k0][0], lane);
        acc_hp = mma_f16(fa_hi, fb, acc_hp);
        acc_hp = mma_f16(fa_lo, fb, acc_hp);
    }
#pragma unroll
    for (int i = 0; i < kAccRegs; ++i) {
        c_f16_pair[out_a_idx(lane, i) * 16 + r] = acc_hp[i];
    }
}

__global__ void __launch_bounds__(32) e2m1_f16x2_probe_kernel(uint32_t * __restrict__ out_mxfp4,
                                                              uint32_t * __restrict__ out_ds41,
                                                              const float * __restrict__ edge_f32,
                                                              float * __restrict__ edge_out) {
    using namespace tqllm_hip::wmma;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
#pragma unroll
    for (uint32_t pass = 0; pass < 8u; ++pass) {
        const uint32_t idx = pass * 32u + lane;
        out_mxfp4[idx] = tqllm_hip::mxfp4::e2m1_f16x2(idx & 15u, idx >> 4);
        out_ds41[idx] = tqllm_hip::ds41::e2m1_f16x2(idx & 15u, idx >> 4);
    }
    // Probe load_f16_frag_from_f32_{finite,sat} and load_f16_frag_pair_from_f32 against identity B on clamping/Inf edge rows.
    alignas(16) __shared__ uint16_t s_id[16][24];
    for (int idx = int(lane); idx < 16 * 16; idx += 32) {
        const int r = idx >> 4, c = idx & 15;
        s_id[r][c] = (r == c) ? uint16_t(0x3C00u) : uint16_t(0u);
    }
    wave_lds_barrier();
    const int r = out_b_idx(lane);
    const F16Frag fid = load_f16_frag_row(&s_id[r][0], lane);
    const F16Frag f_fin = load_f16_frag_from_f32_finite(edge_f32 + r * 16, lane);
    const F16Frag f_sat = load_f16_frag_from_f32_sat(edge_f32 + r * 16, lane);
    F16Frag f_hi, f_lo;
    load_f16_frag_pair_from_f32(edge_f32 + r * 16, lane, f_hi, f_lo);
    const F32Acc c_fin = mma_f16(f_fin, fid, zero_f32());
    const F32Acc c_sat = mma_f16(f_sat, fid, zero_f32());
    const F32Acc c_pair = mma_f16(f_lo, fid, mma_f16(f_hi, fid, zero_f32()));
#pragma unroll
    for (int i = 0; i < kAccRegs; ++i) {
        const int a = out_a_idx(lane, i);
        if (a == r) {
            edge_out[0 * 16 + r] = c_fin[i];
            edge_out[1 * 16 + r] = c_sat[i];
            edge_out[2 * 16 + r] = c_pair[i];
        }
    }
}

__global__ void __launch_bounds__(32)
wmma_bf16_acc_helpers_probe_kernel(const uint16_t * __restrict__ k_bf16,
                                   const uint16_t * __restrict__ q_bf16,
                                   const uint16_t * __restrict__ v_rm,
                                   __nv_bfloat16 * __restrict__ out_s,
                                   __nv_bfloat16 * __restrict__ out_o,
                                   float scale) {
    using namespace tqllm_hip::wmma;
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const int r = out_b_idx(lane);

    alignas(16) __shared__ uint16_t s_v[16 * 24];
    for (int idx = int(lane); idx < 16 * 2; idx += 32) {
        const int row = idx >> 1;
        const int q = idx & 1;
        uint4 v;
        __builtin_memcpy(&v, v_rm + row * 16 + (q << 3), sizeof(v));
        __builtin_memcpy(s_v + row * 24 + (q << 3), &v, sizeof(v));
    }
    wave_lds_barrier();

    // S_acc holds S[q = lane & 15][k = out_a_idx(lane, i)] = sum_d Q[q][d] * K[k][d]
    const BF16Frag fk = load_bf16_frag_row(k_bf16 + r * 16, lane);
    const BF16Frag fq = load_bf16_frag_row(q_bf16 + r * 16, lane);
    const F32Acc s_acc = mma_bf16(fk, fq, zero_f32());
    store_f32_acc_row_bf16(out_s + r * 16, s_acc, scale, lane);

    // Convert S_acc in registers via f32_acc_to_bf16_frag, multiply O = P @ V, and exercise nullptr OOB rows (r >= 11).
    const BF16Frag fp = f32_acc_to_bf16_frag(s_acc, lane);
    const BF16Frag fv = load_bf16_frag_col<24>(s_v, lane);
    const F32Acc o_acc = mma_bf16(fv, fp, zero_f32());
    store_f32_acc_row_bf16((r < 11) ? (out_o + r * 16) : nullptr, o_acc, scale, lane);
}

void test_wmma_primitives(hipStream_t stream) {
    constexpr int M = 16, N = 16, K = 32;
    std::vector<int8_t> h_ai8(M * K), h_bi8(N * K);
    std::vector<uint16_t> h_af16(M * K), h_bf16(N * K);
    std::vector<float> h_abf_f32(M * K), h_apair_f32(M * K);
    std::vector<uint16_t> h_bbf_rm(K * N), h_bf16_rm(K * N);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int v = ((m * 31 + k * 7 + 5) % 21) - 10;
            h_ai8[size_t(m * K + k)] = int8_t(v * 3);
            h_af16[size_t(m * K + k)] = __half_as_ushort(__float2half_rn(float(v) * 0.25f));
            h_abf_f32[size_t(m * K + k)] = float(v) * 0.5f;  // prescaled by 0.5 -> v * 0.25 (exact in BF16)
            h_apair_f32[size_t(m * K + k)] = float(v) * 0.37f + float(k - 16) * 0.000123f;  // needs hi+lo residual
        }
    }
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const int v = ((n * 19 + k * 13 + 3) % 17) - 8;
            h_bi8[size_t(n * K + k)] = int8_t(v * 4);
            h_bf16[size_t(n * K + k)] = __half_as_ushort(__float2half_rn(float(v) * 0.5f));
            h_bbf_rm[size_t(k * N + n)] = __bfloat16_as_ushort(__float2bfloat16_rn(float(v) * 0.5f));
            h_bf16_rm[size_t(k * N + n)] = __half_as_ushort(__float2half_rn(float(v) * 0.25f));
        }
    }

    std::vector<float> h_edge_f32(16 * 16, 0.0f);
    // Diagonal entries exercise finite clamping (100000.f, 1e30f) and +/-Inf across finite/sat/pair loaders.
    h_edge_f32[0 * 16 + 0] = 100000.0f;   // finite > 65504: pair -> 65504 + 34496 = 100000 exact; single -> 65504
    h_edge_f32[1 * 16 + 1] = -100000.0f;
    h_edge_f32[2 * 16 + 2] = 1e30f;       // finite >> 131008: pair -> 65504 + 65504 = 131008; single -> 65504
    h_edge_f32[3 * 16 + 3] = -1e30f;
    h_edge_f32[4 * 16 + 4] = INFINITY;    // sat -> +65504; fin/pair -> +Inf (diagonal B[4][4]=1, off-diag 0*0=0)
    h_edge_f32[5 * 16 + 5] = -INFINITY;
    h_edge_f32[6 * 16 + 6] = 1.25f;

    tqllm_cuda::DevBuf d_ai8(M * K), d_bi8(N * K);
    tqllm_cuda::DevBuf d_ci32(M * N * sizeof(int));
    tqllm_cuda::DevBuf d_af16(M * K * sizeof(uint16_t)), d_bf16(N * K * sizeof(uint16_t));
    tqllm_cuda::DevBuf d_cf16(M * N * sizeof(float));
    tqllm_cuda::DevBuf d_abf(M * K * sizeof(float)), d_bbf(K * N * sizeof(uint16_t)), d_cbf(M * N * sizeof(float));
    tqllm_cuda::DevBuf d_apair(M * K * sizeof(float)), d_bf16rm(K * N * sizeof(uint16_t)), d_cpair(M * N * sizeof(float));
    tqllm_cuda::DevBuf d_e2m1(256 * sizeof(uint32_t)), d_ds41_e2m1(256 * sizeof(uint32_t));
    tqllm_cuda::DevBuf d_edge_in(h_edge_f32.size() * sizeof(float)), d_edge_out(3 * 16 * sizeof(float));
    const bool up_ok =
        hipMemsetAsync(d_ci32.p, 0xff, M * N * sizeof(int), stream) == hipSuccess &&
        hipMemsetAsync(d_cf16.p, 0xff, M * N * sizeof(float), stream) == hipSuccess &&
        hipMemsetAsync(d_cbf.p, 0xff, M * N * sizeof(float), stream) == hipSuccess &&
        hipMemsetAsync(d_cpair.p, 0xff, M * N * sizeof(float), stream) == hipSuccess &&
        hipMemsetAsync(d_e2m1.p, 0x5a, 256 * sizeof(uint32_t), stream) == hipSuccess &&
        hipMemsetAsync(d_ds41_e2m1.p, 0x5a, 256 * sizeof(uint32_t), stream) == hipSuccess &&
        hipMemsetAsync(d_edge_out.p, 0x5a, 3 * 16 * sizeof(float), stream) == hipSuccess &&
        hipMemcpyAsync(d_ai8.p, h_ai8.data(), h_ai8.size(), hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_bi8.p, h_bi8.data(), h_bi8.size(), hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_af16.p, h_af16.data(), h_af16.size() * 2, hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_bf16.p, h_bf16.data(), h_bf16.size() * 2, hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_abf.p, h_abf_f32.data(), h_abf_f32.size() * 4, hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_bbf.p, h_bbf_rm.data(), h_bbf_rm.size() * 2, hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_apair.p, h_apair_f32.data(), h_apair_f32.size() * 4, hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_bf16rm.p, h_bf16_rm.data(), h_bf16_rm.size() * 2, hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_edge_in.p, h_edge_f32.data(), h_edge_f32.size() * 4, hipMemcpyHostToDevice, stream) == hipSuccess;
    if (up_ok) {
        wmma_primitives_kernel<<<1, 32, 0, stream>>>(
            d_ai8.as<int8_t>(), d_bi8.as<int8_t>(), d_ci32.as<int>(),
            d_af16.as<uint16_t>(), d_bf16.as<uint16_t>(), d_cf16.as<float>(),
            d_abf.as<float>(), d_bbf.as<uint16_t>(), d_cbf.as<float>(),
            d_apair.as<float>(), d_bf16rm.as<uint16_t>(), d_cpair.as<float>());
        e2m1_f16x2_probe_kernel<<<1, 32, 0, stream>>>(
            d_e2m1.as<uint32_t>(), d_ds41_e2m1.as<uint32_t>(), d_edge_in.as<float>(), d_edge_out.as<float>());
    }
    const hipError_t launch_e = hipGetLastError();
    std::vector<int> got_i32(M * N, 0);
    std::vector<float> got_f16(M * N, 0.f);
    std::vector<float> got_bf16(M * N, 0.f);
    std::vector<float> got_pair(M * N, 0.f);
    std::vector<uint32_t> got_e2m1(256, 0u), got_ds41_e2m1(256, 0u);
    std::vector<float> got_edge(3 * 16, 0.f);
    const bool d2h_ok = up_ok && launch_e == hipSuccess &&
        hipMemcpyAsync(got_i32.data(), d_ci32.p, got_i32.size() * sizeof(int), hipMemcpyDeviceToHost, stream) == hipSuccess &&
        hipMemcpyAsync(got_f16.data(), d_cf16.p, got_f16.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess &&
        hipMemcpyAsync(got_bf16.data(), d_cbf.p, got_bf16.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess &&
        hipMemcpyAsync(got_pair.data(), d_cpair.p, got_pair.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess &&
        hipMemcpyAsync(got_e2m1.data(), d_e2m1.p, got_e2m1.size() * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) == hipSuccess &&
        hipMemcpyAsync(got_ds41_e2m1.data(), d_ds41_e2m1.p, got_ds41_e2m1.size() * sizeof(uint32_t), hipMemcpyDeviceToHost, stream) == hipSuccess &&
        hipMemcpyAsync(got_edge.data(), d_edge_out.p, got_edge.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess;
    const bool sync_ok = hipStreamSynchronize(stream) == hipSuccess;
    (void) hipGetLastError();
    bool i8_ok = d2h_ok && sync_ok;
    bool f16_ok = d2h_ok && sync_ok;
    bool bf16_ok = d2h_ok && sync_ok;
    bool pair_ok = d2h_ok && sync_ok;
    bool e2m1_ok = d2h_ok && sync_ok;
    bool ds41_e2m1_ok = d2h_ok && sync_ok;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int ri = 0;
            float rf = 0.f;
            float rb = 0.f;
            double rp = 0.0;
            for (int k = 0; k < K; ++k) {
                ri += int(h_ai8[size_t(m * K + k)]) * int(h_bi8[size_t(n * K + k)]);
                rf += __half2float(__ushort_as_half(h_af16[size_t(m * K + k)])) *
                      __half2float(__ushort_as_half(h_bf16[size_t(n * K + k)]));
                rb += __bfloat162float(__float2bfloat16_rn(h_abf_f32[size_t(m * K + k)] * 0.5f)) *
                      __bfloat162float(__ushort_as_bfloat16(h_bbf_rm[size_t(k * N + n)]));
                rp += double(h_apair_f32[size_t(m * K + k)]) *
                      double(__half2float(__ushort_as_half(h_bf16_rm[size_t(k * N + n)])));
            }
            if (got_i32[size_t(m * N + n)] != ri) i8_ok = false;
            if (std::memcmp(&got_f16[size_t(m * N + n)], &rf, sizeof rf) != 0) f16_ok = false;
            if (std::memcmp(&got_bf16[size_t(m * N + n)], &rb, sizeof rb) != 0) bf16_ok = false;
            const float gp = got_pair[size_t(m * N + n)];
            if (!std::isfinite(gp) || std::fabs(double(gp) - rp) > 1e-5) pair_ok = false;
        }
    }
    static constexpr uint16_t kExpectedE2m1[16] = {
        0x0000u, 0x3C00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u, 0x4800u, 0x4A00u,
        0x8000u, 0xBC00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u, 0xC800u, 0xCA00u,
    };
    static constexpr uint16_t kExpectedDs41E2m1[16] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
        0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u,
    };
    for (uint32_t idx = 0; idx < 256u; ++idx) {
        const uint32_t want_mx = uint32_t(kExpectedE2m1[idx & 15u]) | (uint32_t(kExpectedE2m1[idx >> 4]) << 16);
        const uint32_t want_ds = uint32_t(kExpectedDs41E2m1[idx & 15u]) | (uint32_t(kExpectedDs41E2m1[idx >> 4]) << 16);
        if (got_e2m1[idx] != want_mx) e2m1_ok = false;
        if (got_ds41_e2m1[idx] != want_ds) ds41_e2m1_ok = false;
    }
    const bool edge_ok = d2h_ok && sync_ok &&
        got_edge[0 * 16 + 0] == 65504.0f && got_edge[0 * 16 + 1] == -65504.0f &&
        got_edge[0 * 16 + 2] == 65504.0f && got_edge[0 * 16 + 3] == -65504.0f &&
        std::isinf(got_edge[0 * 16 + 4]) && got_edge[0 * 16 + 4] > 0.f &&
        std::isinf(got_edge[0 * 16 + 5]) && got_edge[0 * 16 + 5] < 0.f &&
        got_edge[0 * 16 + 6] == 1.25f &&
        got_edge[1 * 16 + 0] == 65504.0f && got_edge[1 * 16 + 1] == -65504.0f &&
        got_edge[1 * 16 + 4] == 65504.0f && got_edge[1 * 16 + 5] == -65504.0f &&
        got_edge[2 * 16 + 0] == 100000.0f && got_edge[2 * 16 + 1] == -100000.0f &&
        got_edge[2 * 16 + 2] == 131008.0f && got_edge[2 * 16 + 3] == -131008.0f &&
        std::isinf(got_edge[2 * 16 + 4]) && got_edge[2 * 16 + 4] > 0.f &&
        std::isinf(got_edge[2 * 16 + 5]) && got_edge[2 * 16 + 5] < 0.f &&
        got_edge[2 * 16 + 6] == 1.25f;
    check(i8_ok, "wave32 WMMA INT8 16x16x16 (+ wave_lds_barrier) matches CPU reference bit-exact");
    check(f16_ok, "wave32 WMMA FP16 16x16x16 (+ padded stride) matches CPU reference bit-exact");
    check(bf16_ok, "wave32 WMMA BF16 16x16x16 (from_f32 + transposed frag_col) matches CPU reference bit-exact");
    check(pair_ok, "wave32 WMMA FP16 residual-split pair + transposed frag_col matches FP64 reference");
    check(edge_ok, "wave32 WMMA FP16 f32 loaders clamp finite >65504 and preserve/saturate +/-Inf");
    check(e2m1_ok, "v_perm_b32 MXFP4 e2m1_f16x2 matches IEEE FP16 bits across all 256 nibble pairs");
    check(ds41_e2m1_ok, "v_perm_b32 DS4.1 e2m1_f16x2 matches IEEE FP16 bits across all 256 nibble pairs");

    // 5. Probe f32_acc_to_bf16_frag + store_f32_acc_row_bf16 (including nullptr OOB lane guard).
    std::vector<uint16_t> h_k16(16 * 16), h_q16(16 * 16), h_v16(16 * 16);
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            h_k16[size_t(r * 16 + c)] = __bfloat16_as_ushort(__float2bfloat16_rn(float(((r * 5 + c * 3) % 11) - 5) * 0.25f));
            h_q16[size_t(r * 16 + c)] = __bfloat16_as_ushort(__float2bfloat16_rn(float(((r * 7 + c * 11) % 13) - 6) * 0.25f));
            h_v16[size_t(r * 16 + c)] = __bfloat16_as_ushort(__float2bfloat16_rn(float(((r * 3 + c * 5) % 9) - 4) * 0.5f));
        }
    }
    constexpr float kProbeScale = 0.5f;
    std::vector<uint16_t> ref_s(16 * 16), ref_o(16 * 16, uint16_t(0xBEEFu));
    std::vector<float> ref_p(16 * 16, 0.0f);
    for (int q = 0; q < 16; ++q) {
        for (int k = 0; k < 16; ++k) {
            float s = 0.0f;
            for (int d = 0; d < 16; ++d) {
                s += __bfloat162float(__ushort_as_bfloat16(h_q16[size_t(q * 16 + d)])) *
                     __bfloat162float(__ushort_as_bfloat16(h_k16[size_t(k * 16 + d)]));
            }
            ref_s[size_t(q * 16 + k)] = __bfloat16_as_ushort(__float2bfloat16_rn(s * kProbeScale));
            ref_p[size_t(q * 16 + k)] = __bfloat162float(__float2bfloat16_rn(s));
        }
    }
    for (int q = 0; q < 11; ++q) {
        for (int d = 0; d < 16; ++d) {
            float o = 0.0f;
            for (int k = 0; k < 16; ++k) {
                o += ref_p[size_t(q * 16 + k)] *
                     __bfloat162float(__ushort_as_bfloat16(h_v16[size_t(k * 16 + d)]));
            }
            ref_o[size_t(q * 16 + d)] = __bfloat16_as_ushort(__float2bfloat16_rn(o * kProbeScale));
        }
    }
    tqllm_cuda::DevBuf d_k16(16 * 16 * 2), d_q16(16 * 16 * 2), d_v16(16 * 16 * 2);
    tqllm_cuda::DevBuf d_out_s(16 * 16 * 2), d_out_o(16 * 16 * 2);
    std::vector<uint16_t> init_o(16 * 16, uint16_t(0xBEEFu));
    std::vector<uint16_t> got_s(16 * 16, 0u), got_o(16 * 16, 0u);
    const bool bf_up =
        hipMemcpyAsync(d_k16.p, h_k16.data(), 16 * 16 * 2, hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_q16.p, h_q16.data(), 16 * 16 * 2, hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_v16.p, h_v16.data(), 16 * 16 * 2, hipMemcpyHostToDevice, stream) == hipSuccess &&
        hipMemcpyAsync(d_out_o.p, init_o.data(), 16 * 16 * 2, hipMemcpyHostToDevice, stream) == hipSuccess;
    if (bf_up) {
        wmma_bf16_acc_helpers_probe_kernel<<<1, 32, 0, stream>>>(
            d_k16.as<uint16_t>(), d_q16.as<uint16_t>(), d_v16.as<uint16_t>(),
            d_out_s.as<__nv_bfloat16>(), d_out_o.as<__nv_bfloat16>(), kProbeScale);
    }
    const bool bf_ok = bf_up && hipGetLastError() == hipSuccess &&
        hipMemcpyAsync(got_s.data(), d_out_s.p, 16 * 16 * 2, hipMemcpyDeviceToHost, stream) == hipSuccess &&
        hipMemcpyAsync(got_o.data(), d_out_o.p, 16 * 16 * 2, hipMemcpyDeviceToHost, stream) == hipSuccess &&
        hipStreamSynchronize(stream) == hipSuccess &&
        got_s == ref_s && got_o == ref_o;
    check(bf_ok, "wave32 WMMA f32_acc_to_bf16_frag + store_f32_acc_row_bf16 (incl. nullptr OOB) bit-exact");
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
        {
            const std::string id1 = tqllm::gpu_identity();
            const std::string id2 = tqllm::gpu_identity();
            char bus_id[64] = {};
            const bool has_pci = (hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), chosen) == hipSuccess && bus_id[0]);
            if (!has_pci) (void) hipGetLastError();
            std::string pci(bus_id);
            for (char & c : pci) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            const std::string marker = "|pci=" + pci;
            const size_t pos = id1.find(marker);
            bool width_ok = true;
            if (has_pci && pos != std::string::npos) {
                const std::string tail = id1.substr(pos + marker.size());
                if (!tail.empty()) {
                    int w = 0;
                    width_ok = (tail[0] == 'x' && std::sscanf(tail.c_str() + 1, "%d", &w) == 1 && w > 0 && w <= 32);
                }
            }
            check(!id1.empty() && id1 == id2 && (!has_pci || (pos != std::string::npos && width_ok)),
                  "gpu_identity includes exact PCI bus ID and valid optional link width");
            const char uuid[16] = {};
            int probes = 0;
            const std::string exact = tqllm::detail::format_gpu_identity(
                "TestGPU", uuid, "0000:0E:00.1", 0, 14, 0, false,
                [&](const std::string & p) { ++probes; return p == "0000:0e:00.1" ? 8 : 0; });
            const std::string fb = tqllm::detail::format_gpu_identity(
                "TestGPU", uuid, nullptr, 0, 4, 0, false,
                [&](const std::string &) { ++probes; return 16; });
            check(probes == 1 && exact.find("|pci=0000:0e:00.1x8") != std::string::npos &&
                      fb.size() >= 15 && fb.compare(fb.size() - 15, 15, "|pci=0000:04:00") == 0,
                  "format_gpu_identity exact BDF + fallback omits function and skips link-width probe");
        }
        test_builtin_refusal();
        test_kv_memory_and_store(stream.s);
        test_wave32_and_sudot4(stream.s);
        test_wmma_primitives(stream.s);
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
