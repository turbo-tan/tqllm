// Native AMD ROCm/HIP wave32 MoE routing & scatter-copy kernels for MixedExpertCache + NemoChonk.
#include "hip_device.cuh"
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

}  // namespace tqllm_cuda
