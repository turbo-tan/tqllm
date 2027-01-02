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

// Accurate FP32 Gumbel noise -log(-log(u)) for all 23-bit inputs bits in [0, 2^23 - 1],
// u = (bits + 0.5) * 2^-23. Near u -> 1 (r = 2^23 - bits <= 2^17, q = 1 - u <= 2^-6),
// __logf(u) loses relative precision as -log(u) -> 2^-24, whereas q = (float(r) - 0.5f) * 2^-23
// is exact in FP32 and 4th-order Horner for -log(1 - q) keeps |g_f32 - g_f64| < 1e-5 across all 2^23 inputs.
__device__ __forceinline__ float gumbel_f32_fast(uint32_t bits) {
    const uint32_t r = 8388608u - bits;
    float neg_ln_u;
    if (r <= 131072u) {
        const float q = (float(r) - 0.5f) * kGumbelUnit;
        neg_ln_u = q * (1.f + q * (0.5f + q * ((1.f / 3.f) + q * 0.25f)));
    } else {
        const float uf = (float(bits) + 0.5f) * kGumbelUnit;
        neg_ln_u = -__logf(uf);
    }
    return -__logf(neg_ln_u);
}

__device__ __forceinline__ double gumbel_f64(uint32_t bits) {
    const double u = (double(bits) + 0.5) * double(kGumbelUnit);
    return -::log(-::log(u));
}

template <int kStartDelta>
__device__ __forceinline__ void warp_reduce_cand(double & v, uint32_t & id, int & has, int & fin) {
    const unsigned mask = 0xffffffffu;
    for (int d = kStartDelta; d > 0; d >>= 1) {
        const double ov = __shfl_down_sync(mask, v, d);
        const uint32_t oid = __shfl_down_sync(mask, id, d);
        const int oh = __shfl_down_sync(mask, has, d);
        const int of = __shfl_down_sync(mask, fin, d);
        fin |= of;
        if (oh && (!has || better_cand(ov, oid, v, id))) {
            v = ov;
            id = oid;
            has = 1;
        }
    }
}

template <int kWarps>
struct BlockReduceScratch {
    double v[kWarps];
    uint32_t id[kWarps];
    int has[kWarps];
    int fin[kWarps];
};

template <int kWarps>
__device__ __forceinline__ bool block_reduce_cand(double v, uint32_t id, int has, int fin, int lane, int warp,
                                                  BlockReduceScratch<kWarps> & smem, GumbelPartial & out) {
    static_assert(kWarps >= 1 && kWarps <= 32 && (kWarps & (kWarps - 1)) == 0,
                  "gumbel_gpu: kWarps must be a power of 2 in [1, 32]");
    warp_reduce_cand<16>(v, id, has, fin);
    if (lane == 0) {
        smem.v[warp] = v;
        smem.id[warp] = id;
        smem.has[warp] = has;
        smem.fin[warp] = fin;
    }
    __syncthreads();
    if (warp == 0) {
        const bool active = lane < kWarps;
        double bv = active ? smem.v[lane] : -INFINITY;
        uint32_t bi = active ? smem.id[lane] : 0u;
        int bh = active ? smem.has[lane] : 0;
        int bf = active ? smem.fin[lane] : 0;
        warp_reduce_cand<kWarps / 2>(bv, bi, bh, bf);
        if (lane == 0) {
            out = {bv, bi, bh, bf};
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ float lookup_penalty(float pl, uint32_t id, int np,
                                                const uint32_t * s_bloom, const uint32_t * s_pen_id,
                                                const int * s_pen_cnt, float repeat, float freq, float pres) {
    if (np > 0 && (s_bloom[(id >> 5) & 15u] & (1u << (id & 31u)))) {
        for (int k = 0; k < np; ++k) {
            if (s_pen_id[k] == id) return apply_penalty_dev(pl, s_pen_cnt[k], repeat, freq, pres);
        }
    }
    return pl;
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
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint64_t key = keys_param.keys[row];
    const float * row_logits = logits + size_t(row) * size_t(vocab);

    __shared__ uint32_t s_bloom[16];
    __shared__ uint32_t s_pen_id[GumbelGpuSampler::kMaxPenalties];
    __shared__ int s_pen_cnt[GumbelGpuSampler::kMaxPenalties];
    __shared__ float s_wlo[kWarps];
    __shared__ BlockReduceScratch<kWarps> s_red;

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
    int has_cand = 0;
    int any_fin = 0;

    const unsigned mask = 0xffffffffu;
    const uint32_t uvocab = uint32_t(vocab);
    const uint32_t ustride = uint32_t(gridDim.x) * uint32_t(kThreads);
    const uint32_t ui0 = uint32_t(blk * kThreads + tid);

    // Fast exact path: scan the vocabulary in pure FP32 (0 FP64 log calls in the loop), tracking each
    // thread's best estimate with a strict error bound `best_err` and the tightest upper bound `runner_up_hi`
    // of all other finite candidates in that thread. A block-wide lower bound `b_lo = max(best_est - best_err)`
    // then eliminates ~255/256 threads, leaving ~1 thread per block to evaluate exact FP64 once. Any near-tie
    // within error margins or extreme magnitude falls back to the exact FP64 scan, preserving bit-exact parity.
    bool need_exact = !(isfinite(temp) && temp >= 1e-20 && temp <= 1e20);
    if (!need_exact) {
        const float temp_f = float(temp);
        const float g_err_term = temp_f * 2e-4f + 1e-30f;

        float best_est = -INFINITY;
        float best_err = 0.f;
        float runner_up_hi = -INFINITY;
        float best_pl = -INFINITY;
        uint32_t cand_id = 0u;
        bool force_exact = false;

        for (uint32_t i = ui0; i < uvocab; i += ustride) {
            const float raw = row_logits[i];
            if (!isfinite(raw)) continue;
            any_fin = 1;
            float pl = raw;
            if constexpr (WithPenalties) {
                pl = lookup_penalty(pl, i, np, s_bloom, s_pen_id, s_pen_cnt, repeat, freq, pres);
            }
            if (!isfinite(pl) || fabsf(pl) >= 1e30f) {
                force_exact = true;
                continue;
            }
            const float est = pl + temp_f * gumbel_f32_fast(gumbel_bits(key, i));
            const float err = g_err_term + fmaxf(fabsf(pl), fabsf(est)) * 2e-5f;
            if (est > best_est) {
                runner_up_hi = fmaxf(runner_up_hi, best_est + best_err);
                best_est = est;
                best_err = err;
                best_pl = pl;
                cand_id = i;
            } else {
                runner_up_hi = fmaxf(runner_up_hi, est + err);
            }
        }

        const bool has_fin_cand = best_est > -INFINITY;
        float w_lo = has_fin_cand ? (best_est - best_err) : -INFINITY;
        for (int d = 16; d > 0; d >>= 1) w_lo = fmaxf(w_lo, __shfl_xor_sync(mask, w_lo, d));
        if (lane == 0) s_wlo[warp] = w_lo;
        __syncthreads();
        float b_lo = (lane < kWarps) ? s_wlo[lane] : -INFINITY;
        for (int d = kWarps / 2; d > 0; d >>= 1) b_lo = fmaxf(b_lo, __shfl_xor_sync(mask, b_lo, d));
        b_lo = __shfl_sync(mask, b_lo, 0);

        need_exact = force_exact || (has_fin_cand && runner_up_hi >= b_lo);
        if (!need_exact) {
            if (has_fin_cand) {
                if (best_est + best_err >= b_lo) {
                    best_v = double(best_pl) + temp * gumbel_f64(gumbel_bits(key, cand_id));
                    best_id = cand_id;
                    has_cand = 1;
                }
            } else if (ui0 < uvocab) {
                best_v = -INFINITY;
                best_id = ui0;
                has_cand = 1;
            }
        }
    }

    if (need_exact) {
        for (uint32_t i = ui0; i < uvocab; i += ustride) {
            const float raw = row_logits[i];
            const bool fin = isfinite(raw);
            float pl = fin ? raw : -INFINITY;
            if (fin) {
                any_fin = 1;
                if constexpr (WithPenalties) {
                    pl = lookup_penalty(pl, i, np, s_bloom, s_pen_id, s_pen_cnt, repeat, freq, pres);
                }
            }
            double v = double(pl) + temp * gumbel_f64(gumbel_bits(key, i));
            if (isnan(v)) v = -INFINITY;
            if (!has_cand || better_cand(v, i, best_v, best_id)) {
                best_v = v;
                best_id = i;
                has_cand = 1;
            }
        }
    }

    GumbelPartial res{};
    if (block_reduce_cand<kWarps>(best_v, best_id, has_cand, any_fin, lane, warp, s_red, res)) {
        partials[row * GumbelGpuSampler::kBlocksPerRow + blk] = res;
    }
}

__global__ void gumbel_argmax_stage2_k(const GumbelPartial * __restrict__ partials, int * __restrict__ out) {
    static_assert(GumbelGpuSampler::kBlocksPerRow >= 32 &&
                      (GumbelGpuSampler::kBlocksPerRow % 32) == 0 &&
                      (GumbelGpuSampler::kBlocksPerRow / 32) <= 32 &&
                      ((GumbelGpuSampler::kBlocksPerRow & (GumbelGpuSampler::kBlocksPerRow - 1)) == 0),
                  "gumbel_gpu: kBlocksPerRow must be a power of 2 in [32, 1024]");
    constexpr int kWarps = GumbelGpuSampler::kBlocksPerRow / 32;
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const GumbelPartial p = partials[row * GumbelGpuSampler::kBlocksPerRow + tid];
    __shared__ BlockReduceScratch<kWarps> s_red;
    GumbelPartial res{};
    if (block_reduce_cand<kWarps>(p.val, p.id, p.has_cand, p.has_finite, tid & 31, tid >> 5, s_red, res)) {
        out[row] = res.has_finite ? int(res.id) : -1;
    }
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
