// Native AMD ROCm/HIP wave32 MoE routing, scatter-copy, and CPU-pool mailbox kernels.
#include "hip_device.cuh"
#include "moe_cpu_link.hpp"
#include "moe_kernels.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

struct ScatterBatch {
    int n;
    tqllm_cuda::ScatterItem it[tqllm_cuda::kScatterMax];
};

__device__ __forceinline__ int routed_expert_id(const int * __restrict__ ids, int a, int topk, int extra) {
    if (extra < 0) return ids[a];
    return (a % topk == topk - 1) ? extra : ids[(a / topk) * (topk - 1) + (a % topk)];
}

__global__ void scatter_copy_k(ScatterBatch b) {
    const tqllm_cuda::ScatterItem e = b.it[blockIdx.x];
    const unsigned long long part = blockIdx.y;
    const unsigned long long parts = gridDim.y;
    const bool vec = ((reinterpret_cast<uintptr_t>(e.src) | reinterpret_cast<uintptr_t>(e.dst) | e.bytes) & 15u) == 0u;
    if (vec) {
        const uint4 * s = reinterpret_cast<const uint4 *>(e.src);
        uint4 * d = reinterpret_cast<uint4 *>(e.dst);
        const unsigned long long n16 = e.bytes / 16u;
        for (unsigned long long i = part * blockDim.x + threadIdx.x; i < n16; i += parts * blockDim.x) d[i] = s[i];
    } else {
        for (unsigned long long i = part * blockDim.x + threadIdx.x; i < e.bytes; i += parts * blockDim.x) e.dst[i] = e.src[i];
    }
}

__global__ void slots_only_k(const int * __restrict__ ids, const int * __restrict__ slot_of,
                             int count, int topk, int * __restrict__ slots, int extra) {
    const int64_t a = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (a >= count) return;
    const int id = routed_expert_id(ids, int(a), topk, extra);
    slots[a] = id >= 0 ? slot_of[id] : -1;
}

__global__ void dedup_maps_k(const int * __restrict__ ids, const int * __restrict__ slot_of,
                             int count, int topk, int * __restrict__ slots,
                             int * __restrict__ gu, int * __restrict__ dn, int groups, int extra) {
    constexpr int DS = tqllm_cuda::kDedupStride;
    constexpr int DC = tqllm_cuda::kDedupCols;
    const int a = int(threadIdx.x);
    const int64_t init_elems = int64_t(groups) * int64_t(DS);
    for (int64_t i = a; i < init_elems; i += int64_t(blockDim.x)) {
        if (gu) gu[i] = -1;
        if (dn) dn[i] = -1;
    }
    __syncthreads();

    __shared__ int slot[1024];
    __shared__ unsigned char opens[1024];
    const int id = (a >= count) ? -1 : routed_expert_id(ids, a, topk, extra);
    const int s = (id >= 0) ? slot_of[id] : -1;
    if (a < count) {
        slot[a] = s;
        if (slots) slots[a] = s;
    }
    __syncthreads();

    int rank = 0;
    int total = 0;
    int opener = a;
    if (a < count && s >= 0) {
        for (int b = 0; b < count; ++b) {
            if (slot[b] == s) {
                if (b <= a && (rank % DC) == 0) opener = b;
                if (b < a) ++rank;
                ++total;
            }
        }
    }
    if (a < count) opens[a] = (s >= 0 && (rank % DC) == 0) ? 1u : 0u;
    __syncthreads();

    if (a >= count || s < 0) return;

    const int chunk = rank / DC;
    const int col = rank % DC;
    int g = 0;
    for (int b = 0; b < opener; ++b) g += opens[b];
    const int cols = min(DC, total - chunk * DC);
    for (int part = 0; part < 2; ++part) {
        int * e = part ? dn : gu;
        if (!e) continue;
        e += int64_t(g) * DS;
        if (col == 0) {
            e[0] = s;
            e[1] = cols;
        }
        e[2 + col] = part ? a : (a / topk);
        e[2 + DC + col] = a;
    }
}

__global__ void moe_group_slots_k(const int * __restrict__ slots, int count, int experts, int cap,
                                  int * __restrict__ counts, int * __restrict__ groups) {
    const int64_t a = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (a >= count) return;
    const int e = slots[a];
    if (e < 0 || e >= experts) return;
    const int pos = atomicAdd(&counts[e], 1);
    if (pos < cap) groups[int64_t(e) * int64_t(cap) + pos] = int(a);
}

__global__ void cpu_post_k(const int * ids, int n, int k, int kv, const int * cpu_slot, int layer, const __half * x, int h,
                           tqllm::MoeCpuReq * req, __half * xmap, unsigned * job, unsigned * want, int * asg, int * cnt,
                           tqllm_cuda::MoeResLink res) {
    __shared__ int c;
    if (threadIdx.x == 0) {
        int m = 0, r = 0;
        for (int a = 0; a < n * k; ++a) {
            const int e = ids[a];
            if (res.log) res.log[a] = e;
            int s = e >= 0 ? cpu_slot[e] : -1;
            if (s >= 0 && res.remap && res.remap[res.cold_slot[e]] >= 0) { s = -1; ++r; }
            if (s < 0 || m >= tqllm::MoeCpuReq::kMaxAssign) continue;
            const int t = a / k, o = t * kv + (a % k);
            req->asg[m] = o;
            req->expert[m] = s;
            req->token[m] = t;
            asg[m] = o;
            ++m;
        }
        if (res.stats) {
            res.stats[0] += 1ull;
            res.stats[1] += static_cast<unsigned long long>(m);
            res.stats[2] += static_cast<unsigned long long>(r);
            res.stats[3] += static_cast<unsigned long long>(n * k);
        }
        c = m;
        *cnt = m;
        if (m) {
            req->n = n;
            req->count = m;
            req->layer = layer;
        }
    }
    __syncthreads();
    if (c == 0) {
        if (threadIdx.x == 0) *want = 0u;
        return;
    }
    const uint4 * src = reinterpret_cast<const uint4 *>(x);
    uint4 * dst = reinterpret_cast<uint4 *>(xmap);
    const int64_t n16 = int64_t(n) * int64_t(h) / 8;
    for (int64_t i = int64_t(threadIdx.x); i < n16; i += int64_t(blockDim.x)) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned s = *job + 1u;
        if (s == 0u) s = 1u;  // avoid colliding with want == 0 ("no job") sentinel after wraparound
        *job = s;
        *want = s;
        __hip_atomic_store(const_cast<uint32_t *>(&req->seq), s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void cpu_wait_k(const unsigned * want, const unsigned * done, const __nv_bfloat16 * rows, const int * asg,
                           const int * cnt, __nv_bfloat16 * out, int h, uint64_t timeout_ticks) {
    const unsigned w = *want;
    if (!w) return;
    if (threadIdx.x == 0) {
        const uint64_t t0 = static_cast<uint64_t>(wall_clock64());
        while (int(__hip_atomic_load(const_cast<unsigned *>(done), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - w) < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (static_cast<uint64_t>(wall_clock64()) - t0 > timeout_ticks) __builtin_trap();
        }
    }
    __syncthreads();
    __threadfence_system();
    const int c = *cnt;
    const int64_t n8 = int64_t(h) / 4;  // 64-bit system-scoped loads bypass GPU caches for CPU-written mapped host rows
    for (int r = int(blockIdx.x); r < c; r += int(gridDim.x)) {
        const size_t row_off = size_t(asg[r]) * size_t(h);
        const uint64_t * s = reinterpret_cast<const uint64_t *>(rows + row_off);
        uint64_t * d = reinterpret_cast<uint64_t *>(out + row_off);
        for (int64_t i = int64_t(threadIdx.x); i < n8; i += int64_t(blockDim.x)) {
            d[i] = __hip_atomic_load(const_cast<uint64_t *>(s + i), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

uint64_t cpu_wait_timeout_ticks(cudaStream_t stream) {
    constexpr uint64_t kDefaultTicks = 2000000000ull;  // 20 s at 100 MHz default RDNA3/RDNA4 wall clock
    // Surface any pending runtime error before issuing queries that could overwrite ROCm's saved error.
    tqllm_hip::check_launch("moe_cpu_wait");
    int dev = -1;
    if (stream && stream != hipStreamPerThread && stream != hipStreamLegacy) {
        hipDevice_t sdev = -1;
        const hipError_t de = hipStreamGetDevice(stream, &sdev);
        if (de != hipSuccess) {
            (void) hipGetLastError();
            throw std::runtime_error(std::string("moe_cpu_wait: hipStreamGetDevice: ") + hipGetErrorString(de));
        }
        dev = static_cast<int>(sdev);
    } else {
        const hipError_t de = hipGetDevice(&dev);
        if (de != hipSuccess) {
            (void) hipGetLastError();
            throw std::runtime_error(std::string("moe_cpu_wait: hipGetDevice: ") + hipGetErrorString(de));
        }
    }
    int khz = 0;
    const hipError_t ae = hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev);
    if (ae == hipSuccess && khz > 0) return static_cast<uint64_t>(khz) * 20000ull;  // 20 s wall-clock timeout
    if (ae == hipSuccess) return kDefaultTicks;
    if (ae == hipErrorInvalidValue || ae == hipErrorNotSupported) {
        (void) hipGetLastError();
        return kDefaultTicks;
    }
    (void) hipGetLastError();
    throw std::runtime_error(std::string("moe_cpu_wait: hipDeviceGetAttribute: ") + hipGetErrorString(ae));
}

}  // namespace

namespace tqllm_cuda {

void scatter_copy(const ScatterItem * items, int n, cudaStream_t stream, int parts) {
    if (n <= 0) return;
    if (!items) throw std::invalid_argument("scatter_copy: null items");
    parts = std::clamp(parts, 1, 65535);
    for (int off = 0; off < n; off += kScatterMax) {
        ScatterBatch b{};
        b.n = std::min(kScatterMax, n - off);
        for (int i = 0; i < b.n; ++i) b.it[i] = items[off + i];
        scatter_copy_k<<<dim3(unsigned(b.n), unsigned(parts)), 256, 0, stream>>>(b);
        tqllm_hip::check_launch("scatter_copy");
    }
}

void moe_dedup_maps(const int * ids, const int * slot_of, int count, int topk, int * slots,
                    int * gu, int * dn, int groups, cudaStream_t stream, int extra) {
    if (!ids || !slot_of || count <= 0 || topk <= 0)
        throw std::invalid_argument("moe_dedup_maps: invalid shape");
    if (extra >= 0 && topk < 2)
        throw std::invalid_argument("moe_dedup_maps: an extra expert needs topk >= 2");
    if (!gu && !dn) {
        if (!slots) throw std::invalid_argument("moe_dedup_maps: null slots");
        const unsigned grid = unsigned((int64_t(count) + 255) / 256);
        slots_only_k<<<grid, 256, 0, stream>>>(ids, slot_of, count, topk, slots, extra);
        tqllm_hip::check_launch("moe_dedup_maps(slots_only)");
        return;
    }
    if (count > 1024 || groups < count)
        throw std::invalid_argument("moe_dedup_maps: invalid shape");
    const unsigned threads = unsigned(((count + 31) / 32) * 32);
    dedup_maps_k<<<1, threads, 0, stream>>>(ids, slot_of, count, topk, slots, gu, dn, groups, extra);
    tqllm_hip::check_launch("moe_dedup_maps");
}

void moe_group_slots(const int * slots, int count, int experts, int cap, int * counts, int * groups,
                     cudaStream_t stream) {
    if (!slots || !counts || !groups || count <= 0 || experts <= 0 || cap <= 0)
        throw std::invalid_argument("moe_group_slots: invalid shape or pointer");
    const hipError_t me = hipMemsetAsync(counts, 0, size_t(experts) * sizeof(int), stream);
    if (me != hipSuccess) {
        (void) hipGetLastError();
        throw std::runtime_error(std::string("moe_group_slots: hipMemsetAsync: ") + hipGetErrorString(me));
    }
    const unsigned grid = unsigned((int64_t(count) + 255) / 256);
    moe_group_slots_k<<<grid, 256, 0, stream>>>(slots, count, experts, cap, counts, groups);
    tqllm_hip::check_launch("moe_group_slots");
}

void moe_cpu_post(const int * ids, int n, int k, int kv, const int * cpu_slot, int layer, const __half * x, int hidden,
                  MoeCpuLink link, cudaStream_t stream, MoeResLink res) {
    if (!ids || !cpu_slot || !x || !link.req || !link.x || !link.job || !link.want || !link.asg || !link.count ||
        n <= 0 || n > tqllm::MoeCpuReq::kMaxTokens || k <= 0 || kv < k || hidden <= 0 || (hidden % 8) != 0 ||
        int64_t(n - 1) * int64_t(kv) + int64_t(k) > tqllm::MoeCpuReq::kMaxAssign)
        throw std::invalid_argument("moe_cpu_post: invalid shape or pointer");
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(link.x)) & 15u) != 0u)
        throw std::invalid_argument("moe_cpu_post: x and link.x must be 16-byte aligned");
    if (res.remap && !res.cold_slot)
        throw std::invalid_argument("moe_cpu_post: a resident table needs the cold slots");
    cpu_post_k<<<1, 256, 0, stream>>>(ids, n, k, kv, cpu_slot, layer, x, hidden,
                                      static_cast<tqllm::MoeCpuReq *>(link.req), link.x,
                                      link.job, link.want, link.asg, link.count, res);
    tqllm_hip::check_launch("moe_cpu_post");
}

void moe_cpu_wait(MoeCpuLink link, __nv_bfloat16 * out, int hidden, cudaStream_t stream) {
    if (!link.out || !link.done || !link.want || !link.asg || !link.count || !out || hidden <= 0 || (hidden % 8) != 0)
        throw std::invalid_argument("moe_cpu_wait: invalid pointer or shape");
    if (((reinterpret_cast<uintptr_t>(link.out) | reinterpret_cast<uintptr_t>(out)) & 7u) != 0u)
        throw std::invalid_argument("moe_cpu_wait: link.out and out must be 8-byte aligned");
    const uint64_t timeout_ticks = cpu_wait_timeout_ticks(stream);
    cpu_wait_k<<<8, 256, 0, stream>>>(link.want, link.done, link.out, link.asg, link.count, out, hidden, timeout_ticks);
    tqllm_hip::check_launch("moe_cpu_wait");
}

}  // namespace tqllm_cuda
