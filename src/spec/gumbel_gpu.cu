// Exact whole-vocabulary GPU Gumbel-max sampling (see gumbel_gpu.hpp).
#include "gumbel_gpu.hpp"
#include "core/pinned_host_cuda.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace tqllm {
namespace {

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("gumbel_gpu: ") + what + ": " + cudaGetErrorString(err));
}

struct GumbelPartial {
    double val;
    uint32_t id;
    int has_cand;
    int has_finite;
};

struct GumbelKeysParam {
    uint64_t keys[GumbelGpuSampler::kMaxRows];
};

struct GumbelPenaltyBuf {
    float repeat;
    float frequency;
    float presence;
    int n_pen[GumbelGpuSampler::kMaxRows];
    uint32_t pen_id[GumbelGpuSampler::kMaxRows][GumbelGpuSampler::kMaxPenalties];
    int pen_cnt[GumbelGpuSampler::kMaxRows][GumbelGpuSampler::kMaxPenalties];
};

__device__ __forceinline__ bool better_cand(double va, uint32_t ia, double vb, uint32_t ib) {
    return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ float apply_penalty_dev(float lg, int cnt, float repeat, float freq, float pres) {
    if (!cnt) return lg;
    if (repeat != 1.f) lg = lg > 0.f ? (lg / repeat) : (lg * repeat);
    return lg - (freq * float(cnt) + pres);
}

template <bool WithPenalties>
__global__ void gumbel_argmax_stage1_k(const float * __restrict__ logits, int vocab, double temp,
                                       GumbelKeysParam keys_param, const GumbelPenaltyBuf * __restrict__ pen,
                                       GumbelPartial * __restrict__ partials) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    const int row = int(blockIdx.y);
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const uint64_t key = keys_param.keys[row];
    const float * row_logits = logits + size_t(row) * size_t(vocab);

    __shared__ uint32_t s_bloom[16];
    __shared__ uint32_t s_pen_id[GumbelGpuSampler::kMaxPenalties];
    __shared__ int s_pen_cnt[GumbelGpuSampler::kMaxPenalties];
    int np = 0;
    float repeat = 1.f, freq = 0.f, pres = 0.f;
    if constexpr (WithPenalties) {
        if (tid < 16) s_bloom[tid] = 0u;
        __syncthreads();
        np = pen->n_pen[row];
        repeat = pen->repeat;
        freq = pen->frequency;
        pres = pen->presence;
        if (tid < np) {
            const uint32_t pid = pen->pen_id[row][tid];
            s_pen_id[tid] = pid;
            s_pen_cnt[tid] = pen->pen_cnt[row][tid];
            atomicOr(&s_bloom[(pid >> 5) & 15u], 1u << (pid & 31u));
        }
        __syncthreads();
    }

    double best_v = -INFINITY;
    uint32_t best_id = 0u;
    bool has_cand = false;
    int any_fin = 0;

    const int stride = int(gridDim.x) * kThreads;
    for (int i = blk * kThreads + tid; i < vocab; i += stride) {
        const float raw = row_logits[i];
        const bool fin = isfinite(raw);
        float pl = fin ? raw : -INFINITY;
        if (fin) {
            any_fin = 1;
            if constexpr (WithPenalties) {
                if (np > 0 && (s_bloom[(uint32_t(i) >> 5) & 15u] & (1u << (uint32_t(i) & 31u)))) {
                    for (int k = 0; k < np; ++k) {
                        if (s_pen_id[k] == uint32_t(i)) {
                            pl = apply_penalty_dev(pl, s_pen_cnt[k], repeat, freq, pres);
                            break;
                        }
                    }
                }
            }
        }
        const double u = (double(gumbel_bits(key, uint32_t(i))) + 0.5) * double(kGumbelUnit);
        const double v = double(pl) + temp * (-::log(-::log(u)));
        if (!has_cand || better_cand(v, uint32_t(i), best_v, best_id)) {
            best_v = v;
            best_id = uint32_t(i);
            has_cand = true;
        }
    }

    // Warp reduction
    const unsigned mask = 0xffffffffu;
    for (int d = 16; d > 0; d >>= 1) {
        const double ov = __shfl_down_sync(mask, best_v, d);
        const uint32_t oid = __shfl_down_sync(mask, best_id, d);
        const int oh = __shfl_down_sync(mask, has_cand ? 1 : 0, d);
        const int of = __shfl_down_sync(mask, any_fin, d);
        any_fin |= of;
        if (oh && (!has_cand || better_cand(ov, oid, best_v, best_id))) {
            best_v = ov;
            best_id = oid;
            has_cand = true;
        }
    }

    __shared__ double s_v[kWarps];
    __shared__ uint32_t s_id[kWarps];
    __shared__ int s_has[kWarps];
    __shared__ int s_fin[kWarps];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_id[warp] = best_id;
        s_has[warp] = has_cand ? 1 : 0;
        s_fin[warp] = any_fin;
    }
    __syncthreads();

    if (warp == 0) {
        const bool active = lane < kWarps;
        double bv = active ? s_v[lane] : -INFINITY;
        uint32_t bi = active ? s_id[lane] : 0u;
        int bh = active ? s_has[lane] : 0;
        int bf = active ? s_fin[lane] : 0;
        for (int d = 4; d > 0; d >>= 1) {
            const double ov = __shfl_down_sync(mask, bv, d);
            const uint32_t oid = __shfl_down_sync(mask, bi, d);
            const int oh = __shfl_down_sync(mask, bh, d);
            const int of = __shfl_down_sync(mask, bf, d);
            bf |= of;
            if (oh && (!bh || better_cand(ov, oid, bv, bi))) {
                bv = ov;
                bi = oid;
                bh = 1;
            }
        }
        if (lane == 0) {
            partials[row * GumbelGpuSampler::kBlocksPerRow + blk] = {bv, bi, bh, bf};
        }
    }
}

__global__ void gumbel_argmax_stage2_k(const GumbelPartial * __restrict__ partials, int * __restrict__ out) {
    const int row = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const GumbelPartial p = partials[row * GumbelGpuSampler::kBlocksPerRow + lane];
    double bv = p.val;
    uint32_t bi = p.id;
    int bh = p.has_cand;
    int bf = p.has_finite;
    const unsigned mask = 0xffffffffu;
    for (int d = 16; d > 0; d >>= 1) {
        const double ov = __shfl_down_sync(mask, bv, d);
        const uint32_t oid = __shfl_down_sync(mask, bi, d);
        const int oh = __shfl_down_sync(mask, bh, d);
        const int of = __shfl_down_sync(mask, bf, d);
        bf |= of;
        if (oh && (!bh || better_cand(ov, oid, bv, bi))) {
            bv = ov;
            bi = oid;
            bh = 1;
        }
    }
    if (lane == 0) out[row] = bf ? int(bi) : -1;
}

}  // namespace

GumbelGpuSampler::~GumbelGpuSampler() noexcept {
    if (pen_pending_ && pen_done_) (void) cudaEventSynchronize(pen_done_);
    if (pen_done_) cudaEventDestroy(pen_done_);
    if (h_pen_) cudaFreeHost(h_pen_);
    if (d_pen_) cudaFree(d_pen_);
    if (d_partials_) cudaFree(d_partials_);
}

void GumbelGpuSampler::ensure_buffers() {
    if (d_partials_) return;
    check_cuda(cudaMalloc(&d_partials_, size_t(kMaxRows) * size_t(kBlocksPerRow) * sizeof(GumbelPartial)),
               "allocating partials");
}

void GumbelGpuSampler::ensure_penalty_buffers() {
    if (!d_pen_) check_cuda(cudaMalloc(&d_pen_, sizeof(GumbelPenaltyBuf)), "allocating device penalties");
    if (!h_pen_) check_cuda(tqllm::pin_host(reinterpret_cast<void **>(&h_pen_), sizeof(GumbelPenaltyBuf)), "allocating pinned penalties");
    if (!pen_done_) check_cuda(cudaEventCreateWithFlags(&pen_done_, cudaEventDisableTiming), "creating penalty event");
}

void GumbelGpuSampler::sample_rows(const float * logits_dev, int vocab, int rows, const SamplingParams & s,
                                   const uint32_t * positions, const std::vector<uint32_t> & recent,
                                   const uint32_t * verify_ids, int * out_dev, cudaStream_t stream) {
    if (!logits_dev || !positions || !out_dev || vocab <= 0 || rows <= 0 || s.temperature <= 0.f ||
        !full_vocab_draw(s, vocab)) {
        throw std::invalid_argument("gumbel_gpu: invalid sampling arguments");
    }
    ensure_buffers();
    const bool pen_on = s.penalized();
    if (pen_on) ensure_penalty_buffers();

    // Maintain a bounded sliding window matching token_sampling.hpp's kPresenceLastN suffix.
    std::vector<uint32_t> win;
    if (pen_on) {
        const size_t r0 = recent.size() > size_t(kPresenceLastN) ? recent.size() - size_t(kPresenceLastN) : 0u;
        win.assign(recent.begin() + long(r0), recent.end());
        win.reserve(win.size() + size_t(rows));
    }

    const double temp = double(s.temperature);
    auto * partials = static_cast<GumbelPartial *>(d_partials_);
    for (int off = 0; off < rows; off += kMaxRows) {
        const int nr = (rows - off < kMaxRows) ? (rows - off) : kMaxRows;
        GumbelKeysParam kp{};
        for (int r = 0; r < nr; ++r) kp.keys[r] = gumbel_key(s.seed, positions[off + r]);

        if (pen_on) {
            if (pen_pending_) {
                check_cuda(cudaEventSynchronize(pen_done_), "waiting for prior penalty upload");
                pen_pending_ = false;
            }
            auto * hp = static_cast<GumbelPenaltyBuf *>(h_pen_);
            hp->repeat = s.repeat;
            hp->frequency = s.frequency;
            hp->presence = s.presence;
            for (int r = 0; r < nr; ++r) {
                const int global_r = off + r;
                if (global_r > 0 && verify_ids) win.push_back(verify_ids[global_r]);
                const auto pc = penalty_counts(s, win);
                int np = 0;
                for (const auto & [id, cnt] : pc) {
                    if (id < uint32_t(vocab) && np < kMaxPenalties) {
                        hp->pen_id[r][np] = id;
                        hp->pen_cnt[r][np] = cnt;
                        ++np;
                    }
                }
                hp->n_pen[r] = np;
            }
            check_cuda(cudaMemcpyAsync(d_pen_, h_pen_, sizeof(GumbelPenaltyBuf), cudaMemcpyHostToDevice, stream),
                       "uploading penalty table");
            check_cuda(cudaEventRecord(pen_done_, stream), "recording penalty upload");
            pen_pending_ = true;
            gumbel_argmax_stage1_k<true><<<dim3(kBlocksPerRow, unsigned(nr)), 256, 0, stream>>>(
                logits_dev + size_t(off) * size_t(vocab), vocab, temp, kp,
                static_cast<const GumbelPenaltyBuf *>(d_pen_), partials);
        } else {
            gumbel_argmax_stage1_k<false><<<dim3(kBlocksPerRow, unsigned(nr)), 256, 0, stream>>>(
                logits_dev + size_t(off) * size_t(vocab), vocab, temp, kp, nullptr, partials);
        }
        check_cuda(cudaGetLastError(), "launching gumbel_argmax_stage1");
        gumbel_argmax_stage2_k<<<unsigned(nr), kBlocksPerRow, 0, stream>>>(partials, out_dev + off);
        check_cuda(cudaGetLastError(), "launching gumbel_argmax_stage2");
    }
}

}  // namespace tqllm
