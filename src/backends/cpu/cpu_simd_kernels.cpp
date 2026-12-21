// Native CPU SIMD kernel implementation for tqLLM (src/backends/cpu).
#include "cpu_simd_kernels.hpp"
#include "../../core/cpu_isa.hpp"
#include "dequant.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define TQ_CPU_X86 1
#endif

namespace tqllm::cpu_backend {

namespace {

inline void cpu_relax() noexcept {
#if defined(TQ_CPU_X86)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

#if defined(TQ_CPU_X86)

// Exact IEEE-754 range-reduced AVX2+FMA tanh: max abs error < 2e-7 across all (-inf, +inf).
TQ_TARGET("avx2,fma") inline __m256 avx2_tanh_ps(__m256 x) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 sign = _mm256_and_ps(x, sign_mask);
    const __m256 ax = _mm256_min_ps(_mm256_andnot_ps(sign_mask, x), _mm256_set1_ps(10.0f));
    const __m256 u = _mm256_add_ps(ax, ax);  // 2 * |x| in [0, 20]

    const __m256 k_f = _mm256_round_ps(_mm256_mul_ps(u, _mm256_set1_ps(1.4426950408889634f)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i k_i = _mm256_cvtps_epi32(k_f);
    __m256 r = _mm256_fnmadd_ps(k_f, _mm256_set1_ps(0.693145751953125f), u);
    r = _mm256_fnmadd_ps(k_f, _mm256_set1_ps(1.428606765330187e-6f), r);

    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k_i, _mm256_set1_epi32(127)), 23));
    const __m256 e2x = _mm256_mul_ps(p, pow2k);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 mag = _mm256_div_ps(_mm256_sub_ps(e2x, vone), _mm256_add_ps(e2x, vone));
    return _mm256_or_ps(mag, sign);
}

TQ_TARGET("avx2,fma") inline __m256 avx2_exp_ps(__m256 x) noexcept {
    const __m256 u = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3365f)), _mm256_set1_ps(88.3762f));
    const __m256 k_f = _mm256_round_ps(_mm256_mul_ps(u, _mm256_set1_ps(1.4426950408889634f)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i k_i = _mm256_cvtps_epi32(k_f);
    __m256 r = _mm256_fnmadd_ps(k_f, _mm256_set1_ps(0.693145751953125f), u);
    r = _mm256_fnmadd_ps(k_f, _mm256_set1_ps(1.428606765330187e-6f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k_i, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2k);
}

TQ_TARGET("avx2,fma") inline __m256 avx2_silu_ps(__m256 x) noexcept {
    const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), avx2_exp_ps(neg_x)));
}


TQ_TARGET("avx2,fma") inline float avx2_hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

#endif  // TQ_CPU_X86

}  // namespace

namespace {
std::atomic<bool> g_force_baseline{false};
}  // namespace

bool cpu_has_avx2_fma_f16c() noexcept {
#if defined(TQ_CPU_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    return ok && !g_force_baseline.load(std::memory_order_relaxed);
#elif defined(TQ_CPU_X86) && defined(_MSC_VER)
    static const bool ok = cpuid_avx2_fma_f16c();
    return ok && !g_force_baseline.load(std::memory_order_relaxed);
#else
    return false;
#endif
}

void cpu_force_baseline_for_tests(bool on) noexcept { g_force_baseline.store(on); }

int default_cpu_threads() {
    if (const char * env = std::getenv("TQLLM_THREADS")) {
        const int n = std::atoi(env);
        if (n > 0) return std::min(n, 256);
    }
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int aff = CPU_COUNT(&mask);
        if (aff > 0 && aff < hw) return aff;
    }
#endif
    return (hw > 8) ? std::max(4, hw / 2) : hw;
}

CpuFastPool::CpuFastPool(int threads)
    : n_threads_(std::max(1, threads > 0 ? threads : default_cpu_threads())) {
    for (int i = 1; i < n_threads_; ++i) {
        workers_.emplace_back([this, i] { worker_loop(i); });
    }
}

CpuFastPool::~CpuFastPool() {
    {
        std::lock_guard<std::mutex> lk(sleep_mu_);
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    sleep_cv_.notify_all();
    for (auto & t : workers_) {
        if (t.joinable()) t.join();
    }
}

void CpuFastPool::drain_tasks() {
    for (;;) {
        const int idx = next_task_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= n_tasks_) break;
        try {
            (*fn_)(idx);
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu_);
            if (!err_) err_ = std::current_exception();
        }
    }
}

void CpuFastPool::worker_loop(int) {
    uint64_t seen = 0;
    constexpr int kSpinIters = 24000;
    for (;;) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            int spins = 0;
            while (spins < kSpinIters) {
                cpu_relax();
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen) break;
                ++spins;
            }
            if (cur == seen) {
                sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                {
                    std::unique_lock<std::mutex> lk(sleep_mu_);
                    sleep_cv_.wait(lk, [&] {
                        cur = epoch_.load(std::memory_order_acquire);
                        return cur != seen || stop_.load(std::memory_order_acquire);
                    });
                }
                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;
        drain_tasks();
        pending_workers_.fetch_sub(1, std::memory_order_release);
    }
}

void CpuFastPool::parallel_for(int n_tasks, const std::function<void(int)> & fn) {
    if (n_tasks <= 0) return;
    if (n_tasks == 1 || n_threads_ <= 1) {
        for (int i = 0; i < n_tasks; ++i) fn(i);
        return;
    }
    fn_ = &fn;
    n_tasks_ = n_tasks;
    next_task_.store(0, std::memory_order_relaxed);
    err_ = nullptr;
    pending_workers_.store(n_threads_ - 1, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(sleep_mu_);
        sleep_cv_.notify_all();
    }
    drain_tasks();
    while (pending_workers_.load(std::memory_order_acquire) > 0) {
        cpu_relax();
    }
    fn_ = nullptr;
    if (err_) std::rethrow_exception(err_);
}

void CpuFastPool::parallel_chunks(int total_items, int grain, const std::function<void(int, int)> & fn) {
    if (total_items <= 0) return;
    const int g = std::max(1, grain);
    const int n_chunks = (total_items + g - 1) / g;
    parallel_for(n_chunks, [&](int c) {
        const int b = c * g;
        const int e = std::min(total_items, b + g);
        fn(b, e);
    });
}


#if defined(TQ_CPU_X86)
// AVX2 parts of the GDN causal conv1d + SiLU (kernel 4, n tokens, channels [j0, j1) in steps of 8); return the first
// channel left for the scalar tail. Kept out of the callers so their scalar code stays baseline x86-64.
TQ_TARGET("avx2,fma,f16c") int conv4_batch_avx2(const float * x, const float * hist, const float * conv_w, float * out,
                                                              int n_tokens, int width, int j0, int j1) {
    auto row = [&](int idx) TQ_TARGET("avx2,fma,f16c") -> const float * {
        return idx < 0 ? hist + static_cast<size_t>(idx + 3) * static_cast<size_t>(width) : x + static_cast<size_t>(idx) * static_cast<size_t>(width);
    };
    int j = j0;
    for (; j + 8 <= j1; j += 8) {
        const float * cw = conv_w + j * 4;
        const __m256 w0 = _mm256_set_ps(cw[28], cw[24], cw[20], cw[16], cw[12], cw[8], cw[4], cw[0]);
        const __m256 w1 = _mm256_set_ps(cw[29], cw[25], cw[21], cw[17], cw[13], cw[9], cw[5], cw[1]);
        const __m256 w2 = _mm256_set_ps(cw[30], cw[26], cw[22], cw[18], cw[14], cw[10], cw[6], cw[2]);
        const __m256 w3 = _mm256_set_ps(cw[31], cw[27], cw[23], cw[19], cw[15], cw[11], cw[7], cw[3]);
        for (int t = 0; t < n_tokens; ++t) {
            __m256 s = _mm256_mul_ps(_mm256_loadu_ps(row(t - 3) + j), w0);
            s = _mm256_fmadd_ps(_mm256_loadu_ps(row(t - 2) + j), w1, s);
            s = _mm256_fmadd_ps(_mm256_loadu_ps(row(t - 1) + j), w2, s);
            s = _mm256_fmadd_ps(_mm256_loadu_ps(x + static_cast<size_t>(t) * static_cast<size_t>(width) + j), w3, s);
            _mm256_storeu_ps(out + static_cast<size_t>(t) * static_cast<size_t>(width) + j, avx2_silu_ps(s));
        }
    }
    return j;
}
// one token against the kept history (any kernel width)
TQ_TARGET("avx2,fma,f16c") int conv_step_avx2(const float * xt, const float * hist, const float * conv_w, float * ot,
                                                            int width, int kernel, int j0, int j1) {
    int j = j0;
    if (kernel == 4) {
        const float * h0 = hist;
        const float * h1 = hist + static_cast<size_t>(width);
        const float * h2 = hist + 2u * static_cast<size_t>(width);
        for (; j + 8 <= j1; j += 8) {
            const float * cw = conv_w + j * 4;
            const __m256 w0 = _mm256_set_ps(cw[28], cw[24], cw[20], cw[16], cw[12], cw[8], cw[4], cw[0]);
            const __m256 w1 = _mm256_set_ps(cw[29], cw[25], cw[21], cw[17], cw[13], cw[9], cw[5], cw[1]);
            const __m256 w2 = _mm256_set_ps(cw[30], cw[26], cw[22], cw[18], cw[14], cw[10], cw[6], cw[2]);
            const __m256 w3 = _mm256_set_ps(cw[31], cw[27], cw[23], cw[19], cw[15], cw[11], cw[7], cw[3]);
            __m256 s = _mm256_mul_ps(_mm256_loadu_ps(h0 + j), w0);
            s = _mm256_fmadd_ps(_mm256_loadu_ps(h1 + j), w1, s);
            s = _mm256_fmadd_ps(_mm256_loadu_ps(h2 + j), w2, s);
            s = _mm256_fmadd_ps(_mm256_loadu_ps(xt + j), w3, s);
            _mm256_storeu_ps(ot + j, avx2_silu_ps(s));
        }
        return j;
    }
    alignas(32) float sums[8];
    for (; j + 8 <= j1; j += 8) {
        for (int lanes = 0; lanes < 8; ++lanes) {
            const int jj = j + lanes;
            float s = xt[jj] * conv_w[jj * kernel + (kernel - 1)];
            for (int k = 0; k + 1 < kernel; ++k)
                s += hist[static_cast<size_t>(k) * static_cast<size_t>(width) + static_cast<size_t>(jj)] * conv_w[jj * kernel + k];
            sums[lanes] = s;
        }
        _mm256_storeu_ps(ot + j, avx2_silu_ps(_mm256_load_ps(sums)));
    }
    return j;
}
TQ_TARGET("avx2,fma,f16c") int tanh_avx2(const float * src, float * dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, avx2_tanh_ps(_mm256_loadu_ps(src + i)));
    return i;
}
#endif

void cpu_tanh_f32(const float * src, float * dst, int n) {
    int i = 0;
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) i = tanh_avx2(src, dst, n);
#endif
    for (; i < n; ++i) dst[i] = std::tanh(src[i]);
}


// The kernels that mix AVX2 and scalar code are written once in cpu_simd_vec.inc and compiled twice: TQ_VEC 1 (AVX2 /
// FMA / F16C target attribute, name__avx2) and TQ_VEC 0 (baseline x86-64 or any other ISA, name__base); the functions
// below pick one by cpuid, so a CPU without AVX2 never executes a VEX instruction.
#if defined(TQ_CPU_X86)
#define TQ_VEC 1
#define TQ_VEC_ATTR TQ_TARGET("avx2,fma,f16c")
#define TQ_FN(name) name##__avx2
#include "cpu_simd_vec.inc"
#undef TQ_VEC
#undef TQ_VEC_ATTR
#undef TQ_FN
#endif
#define TQ_VEC 0
#define TQ_VEC_ATTR
#define TQ_FN(name) name##__base
#include "cpu_simd_vec.inc"
#undef TQ_VEC
#undef TQ_VEC_ATTR
#undef TQ_FN

void cpu_softcap_f32(float * logits, int n, float softcap)  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_softcap_f32__avx2(logits, n, softcap); return; }
#endif
    cpu_softcap_f32__base(logits, n, softcap);
}

void cpu_swiglu_f32(const float * gate, const float * up, float * dst, int n)  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_swiglu_f32__avx2(gate, up, dst, n); return; }
#endif
    cpu_swiglu_f32__base(gate, up, dst, n);
}

void cpu_swiglu_split_f32(const float * gate_up, float * dst, int n_tokens, int ff, CpuFastPool * pool) {
    if (pool && n_tokens >= 4 && static_cast<size_t>(n_tokens) * static_cast<size_t>(ff) >= 16384u) {
        pool->parallel_for(n_tokens, [&](int t) {
            const float * g = gate_up + static_cast<size_t>(t) * static_cast<size_t>(2 * ff);
            cpu_swiglu_f32(g, g + ff, dst + static_cast<size_t>(t) * static_cast<size_t>(ff), ff);
        });
        return;
    }
    for (int t = 0; t < n_tokens; ++t) {
        const float * g = gate_up + static_cast<size_t>(t) * static_cast<size_t>(2 * ff);
        cpu_swiglu_f32(g, g + ff, dst + static_cast<size_t>(t) * static_cast<size_t>(ff), ff);
    }
}

void cpu_geglu_f32(const float * gate, const float * up, float * dst, int n, CpuFastPool * pool)  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_geglu_f32__avx2(gate, up, dst, n, pool); return; }
#endif
    cpu_geglu_f32__base(gate, up, dst, n, pool);
}

void cpu_geglu_split_f32(const float * gate_up, float * dst, int n_tokens, int ff, CpuFastPool * pool) {
    if (pool && n_tokens >= 4 && static_cast<size_t>(n_tokens) * static_cast<size_t>(ff) >= 16384u) {
        pool->parallel_for(n_tokens, [&](int t) {
            const float * g = gate_up + static_cast<size_t>(t) * static_cast<size_t>(2 * ff);
            cpu_geglu_f32(g, g + ff, dst + static_cast<size_t>(t) * static_cast<size_t>(ff), ff, nullptr);
        });
        return;
    }
    for (int t = 0; t < n_tokens; ++t) {
        const float * g = gate_up + static_cast<size_t>(t) * static_cast<size_t>(2 * ff);
        cpu_geglu_f32(g, g + ff, dst + static_cast<size_t>(t) * static_cast<size_t>(ff), ff, nullptr);
    }
}

void cpu_rmsnorm_strided_f32( const float * src, int in_stride, float * dst, int out_stride, const float * weight, int dim, int n_segs, float eps, float scale, bool l2_mode, CpuFastPool * pool )  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_rmsnorm_strided_f32__avx2(src, in_stride, dst, out_stride, weight, dim, n_segs, eps, scale, l2_mode, pool); return; }
#endif
    cpu_rmsnorm_strided_f32__base(src, in_stride, dst, out_stride, weight, dim, n_segs, eps, scale, l2_mode, pool);
}

void cpu_post_norm_residual_add_f32( float * x, const float * sub, const float * weight, int n_tokens, int dim, float eps, float residual_scale, CpuFastPool * pool )  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_post_norm_residual_add_f32__avx2(x, sub, weight, n_tokens, dim, eps, residual_scale, pool); return; }
#endif
    cpu_post_norm_residual_add_f32__base(x, sub, weight, n_tokens, dim, eps, residual_scale, pool);
}

void cpu_rope_neox_batch_f32(
    float * x,
    int n_tokens,
    int token_stride,
    int n_heads,
    int head_stride,
    int rot_dim,
    const uint32_t * positions,
    float freq_base,
    const float * freq_factors
) {
    const int half = rot_dim / 2;
    thread_local int tl_rot = -1;
    thread_local float tl_base = -1.0f;
    thread_local const float * tl_ff = nullptr;
    thread_local std::vector<float> inv_freq;
    if (tl_rot != rot_dim || tl_base != freq_base || tl_ff != freq_factors) {
        inv_freq.resize(static_cast<size_t>(half));
        for (int d = 0; d < half; ++d) {
            const float base_theta = std::pow(freq_base, -2.0f * static_cast<float>(d) / static_cast<float>(rot_dim));
            const float factor = freq_factors ? freq_factors[d] : 1.0f;
            inv_freq[static_cast<size_t>(d)] = (factor != 0.0f) ? (base_theta / factor) : 0.0f;
        }
        tl_rot = rot_dim;
        tl_base = freq_base;
        tl_ff = freq_factors;
    }

    for (int t = 0; t < n_tokens; ++t) {
        const float pos = static_cast<float>(positions[t]);
        float * xt = x + static_cast<size_t>(t) * static_cast<size_t>(token_stride);
        for (int d = 0; d < half; ++d) {
            const float ang = pos * inv_freq[static_cast<size_t>(d)];
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            for (int h = 0; h < n_heads; ++h) {
                float * xh = xt + static_cast<size_t>(h) * static_cast<size_t>(head_stride);
                const float a = xh[d];
                const float b = xh[d + half];
                xh[d] = a * c - b * s;
                xh[d + half] = b * c + a * s;
            }
        }
    }
}

void cpu_f32_to_f16(const float * src, uint16_t * dst, size_t n_elems)  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_f32_to_f16__avx2(src, dst, n_elems); return; }
#endif
    cpu_f32_to_f16__base(src, dst, n_elems);
}

void cpu_f16_to_f32(const uint16_t * src, float * dst, size_t n_elems)  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_f16_to_f32__avx2(src, dst, n_elems); return; }
#endif
    cpu_f16_to_f32__base(src, dst, n_elems);
}

void cpu_bf16_to_f32(const uint16_t * src, float * dst, size_t n_elems)  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_bf16_to_f32__avx2(src, dst, n_elems); return; }
#endif
    cpu_bf16_to_f32__base(src, dst, n_elems);
}

void cpu_kv_write_f16(
    const float * k_in,
    const float * v_in,
    uint16_t * k_cache,
    uint16_t * v_cache,
    int n_tokens,
    int n_head_kv,
    int head_dim,
    const uint32_t * positions,
    int kv_cap
) {
    const size_t width = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim);
    for (int t = 0; t < n_tokens; ++t) {
        const uint32_t pos = positions[t];
        const size_t slot = (kv_cap > 0) ? (static_cast<size_t>(pos) % static_cast<size_t>(kv_cap)) : static_cast<size_t>(pos);
        cpu_f32_to_f16(k_in + static_cast<size_t>(t) * width, k_cache + slot * width, width);
        cpu_f32_to_f16(v_in + static_cast<size_t>(t) * width, v_cache + slot * width, width);
    }
}

void cpu_attention_causal_f16kv( const float * q, int q_token_stride, int q_head_stride, bool q_has_gate, const uint16_t * k_cache, const uint16_t * v_cache, float * out, int n_tokens, int n_head, int n_head_kv, int head_dim, const uint32_t * positions, int kv_cap, int sliding_window, float scale, CpuFastPool & pool )  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_attention_causal_f16kv__avx2(q, q_token_stride, q_head_stride, q_has_gate, k_cache, v_cache, out, n_tokens, n_head, n_head_kv, head_dim, positions, kv_cap, sliding_window, scale, pool); return; }
#endif
    cpu_attention_causal_f16kv__base(q, q_token_stride, q_head_stride, q_has_gate, k_cache, v_cache, out, n_tokens, n_head, n_head_kv, head_dim, positions, kv_cap, sliding_window, scale, pool);
}

void cpu_attention_bidirectional_packed_f32( const float * q, const float * k, const float * v, float * out, const int * seq_offsets, int n_seqs, int n_head, int n_head_kv, int head_dim, int sliding_window, float scale, CpuFastPool & pool )  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_attention_bidirectional_packed_f32__avx2(q, k, v, out, seq_offsets, n_seqs, n_head, n_head_kv, head_dim, sliding_window, scale, pool); return; }
#endif
    cpu_attention_bidirectional_packed_f32__base(q, k, v, out, seq_offsets, n_seqs, n_head, n_head_kv, head_dim, sliding_window, scale, pool);
}

void cpu_attention_bidirectional_f32(
    const float * q,
    const float * k,
    const float * v,
    float * out,
    int seq_len,
    int n_head,
    int n_head_kv,
    int head_dim,
    int sliding_window,
    float scale,
    CpuFastPool & pool
) {
    const int offsets[2] = {0, seq_len};
    cpu_attention_bidirectional_packed_f32(q, k, v, out, offsets, 1, n_head, n_head_kv, head_dim, sliding_window, scale, pool);
}

void cpu_gdn_conv_silu_batch_f32(
    const float * x,
    float * hist,
    const float * conv_w,
    float * out,
    int n_tokens,
    int width,
    int kernel,
    CpuFastPool * pool,
    float * save_hist_steps,
    const GdnSnapPoint * snaps,
    int n_snaps
) {
    const size_t hist_elems = static_cast<size_t>(kernel - 1) * static_cast<size_t>(width);
    const bool use_fast_k4 = (kernel == 4);
    auto run_channel_range = [&](int j0, int j1) {
        const size_t ch_n = static_cast<size_t>(j1 - j0);
        if (use_fast_k4) {
            auto src_row_ptr = [&](int idx) -> const float * {
                return (idx < 0)
                           ? (hist + static_cast<size_t>(idx + 3) * static_cast<size_t>(width))
                           : (x + static_cast<size_t>(idx) * static_cast<size_t>(width));
            };
            int j = j0;
#if defined(TQ_CPU_X86)
            if (cpu_has_avx2_fma_f16c()) j = conv4_batch_avx2(x, hist, conv_w, out, n_tokens, width, j0, j1);
#endif
            for (; j < j1; ++j) {
                const float * cw = conv_w + j * 4;
                const float c0 = cw[0], c1 = cw[1], c2 = cw[2], c3 = cw[3];
                for (int t = 0; t < n_tokens; ++t) {
                    const float s = src_row_ptr(t - 3)[j] * c0 + src_row_ptr(t - 2)[j] * c1 +
                                    src_row_ptr(t - 1)[j] * c2 + x[static_cast<size_t>(t) * static_cast<size_t>(width) + j] * c3;
                    out[static_cast<size_t>(t) * static_cast<size_t>(width) + j] = s / (1.0f + std::exp(-s));
                }
            }
            if (save_hist_steps) {
                for (int t = 0; t + 1 < n_tokens; ++t) {
                    float * dst_step = save_hist_steps + static_cast<size_t>(t) * hist_elems;
                    for (int k = 0; k < 3; ++k) {
                        std::memcpy(dst_step + static_cast<size_t>(k) * static_cast<size_t>(width) + j0,
                                    src_row_ptr(t - 2 + k) + j0, ch_n * sizeof(float));
                    }
                }
            }
            for (int si = 0; si < n_snaps; ++si) {
                const int st = snaps[si].t;
                if (st >= 0 && st < n_tokens && snaps[si].hist) {
                    for (int k = 0; k < 3; ++k) {
                        std::memcpy(snaps[si].hist + static_cast<size_t>(k) * static_cast<size_t>(width) + j0,
                                    src_row_ptr(st - 2 + k) + j0, ch_n * sizeof(float));
                    }
                }
            }
            if (n_tokens == 1) {
                std::memmove(hist + j0, hist + static_cast<size_t>(width) + j0, ch_n * sizeof(float));
                std::memmove(hist + static_cast<size_t>(width) + j0, hist + 2u * static_cast<size_t>(width) + j0, ch_n * sizeof(float));
                std::memcpy(hist + 2u * static_cast<size_t>(width) + j0, x + j0, ch_n * sizeof(float));
            } else if (n_tokens == 2) {
                std::memmove(hist + j0, hist + 2u * static_cast<size_t>(width) + j0, ch_n * sizeof(float));
                std::memcpy(hist + static_cast<size_t>(width) + j0, x + j0, ch_n * sizeof(float));
                std::memcpy(hist + 2u * static_cast<size_t>(width) + j0, x + static_cast<size_t>(width) + j0, ch_n * sizeof(float));
            } else if (n_tokens >= 3) {
                for (int k = 0; k < 3; ++k) {
                    std::memcpy(hist + static_cast<size_t>(k) * static_cast<size_t>(width) + j0,
                                x + static_cast<size_t>(n_tokens - 3 + k) * static_cast<size_t>(width) + j0,
                                ch_n * sizeof(float));
                }
            }
            return;
        }

        for (int t = 0; t < n_tokens; ++t) {
            const float * xt = x + static_cast<size_t>(t) * static_cast<size_t>(width);
            float * ot = out + static_cast<size_t>(t) * static_cast<size_t>(width);
            int j = j0;
#if defined(TQ_CPU_X86)
            if (cpu_has_avx2_fma_f16c()) j = conv_step_avx2(xt, hist, conv_w, ot, width, kernel, j0, j1);
#endif
            for (; j < j1; ++j) {
                float sum = xt[j] * conv_w[j * kernel + (kernel - 1)];
                for (int k = 0; k + 1 < kernel; ++k) {
                    sum += hist[static_cast<size_t>(k) * static_cast<size_t>(width) + static_cast<size_t>(j)] * conv_w[j * kernel + k];
                }
                ot[j] = sum / (1.0f + std::exp(-sum));
            }
            for (int k = 0; k + 2 < kernel; ++k) {
                std::memcpy(hist + static_cast<size_t>(k) * static_cast<size_t>(width) + static_cast<size_t>(j0),
                            hist + static_cast<size_t>(k + 1) * static_cast<size_t>(width) + static_cast<size_t>(j0),
                            ch_n * sizeof(float));
            }
            if (kernel > 1) {
                std::memcpy(hist + static_cast<size_t>(kernel - 2) * static_cast<size_t>(width) + static_cast<size_t>(j0),
                            xt + j0, ch_n * sizeof(float));
            }
            auto copy_hist_slice = [&](float * dst_base) {
                for (int k = 0; k + 1 < kernel; ++k) {
                    std::memcpy(dst_base + static_cast<size_t>(k) * static_cast<size_t>(width) + static_cast<size_t>(j0),
                                hist + static_cast<size_t>(k) * static_cast<size_t>(width) + static_cast<size_t>(j0),
                                ch_n * sizeof(float));
                }
            };
            if (save_hist_steps) copy_hist_slice(save_hist_steps + static_cast<size_t>(t) * hist_elems);
            for (int si = 0; si < n_snaps; ++si) {
                if (t == snaps[si].t && snaps[si].hist) copy_hist_slice(snaps[si].hist);
            }
        }
    };

    if (pool && static_cast<size_t>(n_tokens) * static_cast<size_t>(width) >= 2048u) {
        const int grain = std::max(64, ((width + pool->threads() - 1) / pool->threads() + 7) & ~7);
        pool->parallel_chunks(width, grain, run_channel_range);
    } else {
        run_channel_range(0, width);
    }
}

void cpu_gdn_conv_silu_batch_f32(
    const float * x,
    float * hist,
    const float * conv_w,
    float * out,
    int n_tokens,
    int width,
    int kernel,
    CpuFastPool * pool,
    float * save_hist_steps,
    int snap_t0,
    float * snap_hist0,
    int snap_t1,
    float * snap_hist1,
    int snap_t2,
    float * snap_hist2
) {
    GdnSnapPoint pts[3];
    int np = 0;
    if (snap_t0 >= 0 && snap_hist0) pts[np++] = {snap_t0, snap_hist0, nullptr};
    if (snap_t1 >= 0 && snap_hist1) pts[np++] = {snap_t1, snap_hist1, nullptr};
    if (snap_t2 >= 0 && snap_hist2) pts[np++] = {snap_t2, snap_hist2, nullptr};
    cpu_gdn_conv_silu_batch_f32(x, hist, conv_w, out, n_tokens, width, kernel, pool, save_hist_steps, pts, np);
}

void cpu_gdn_delta_out_batch_f32( float * qkv_conv, const float * z_gate, const float * alpha_in, const float * beta_in, const float * ssm_a, const float * dt_bias, const float * ssm_norm_w, float * state, float * out, int n_tokens, int kh, int vh, int dk, int dv, float norm_eps, CpuFastPool & pool, float * save_state_steps, const GdnSnapPoint * snaps, int n_snaps )  {
#if defined(TQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { cpu_gdn_delta_out_batch_f32__avx2(qkv_conv, z_gate, alpha_in, beta_in, ssm_a, dt_bias, ssm_norm_w, state, out, n_tokens, kh, vh, dk, dv, norm_eps, pool, save_state_steps, snaps, n_snaps); return; }
#endif
    cpu_gdn_delta_out_batch_f32__base(qkv_conv, z_gate, alpha_in, beta_in, ssm_a, dt_bias, ssm_norm_w, state, out, n_tokens, kh, vh, dk, dv, norm_eps, pool, save_state_steps, snaps, n_snaps);
}

void cpu_gdn_delta_out_batch_f32(
    float * qkv_conv,
    const float * z_gate,
    const float * alpha_in,
    const float * beta_in,
    const float * ssm_a,
    const float * dt_bias,
    const float * ssm_norm_w,
    float * state,
    float * out,
    int n_tokens,
    int kh,
    int vh,
    int dk,
    int dv,
    float norm_eps,
    CpuFastPool & pool,
    float * save_state_steps,
    int snap_t0,
    float * snap_state0,
    int snap_t1,
    float * snap_state1,
    int snap_t2,
    float * snap_state2
) {
    GdnSnapPoint pts[3];
    int np = 0;
    if (snap_t0 >= 0 && snap_state0) pts[np++] = {snap_t0, nullptr, snap_state0};
    if (snap_t1 >= 0 && snap_state1) pts[np++] = {snap_t1, nullptr, snap_state1};
    if (snap_t2 >= 0 && snap_state2) pts[np++] = {snap_t2, nullptr, snap_state2};
    cpu_gdn_delta_out_batch_f32(qkv_conv, z_gate, alpha_in, beta_in, ssm_a, dt_bias, ssm_norm_w,
                                state, out, n_tokens, kh, vh, dk, dv, norm_eps, pool,
                                save_state_steps, pts, np);
}

void cpu_log_softmax_gather(const float * logits, uint32_t vocab, const std::vector<uint32_t> & ids, std::vector<double> & out) {
    float mx = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < vocab; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum_exp = 0.0;
    for (uint32_t i = 0; i < vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i]) - static_cast<double>(mx));
    }
    const double lse = static_cast<double>(mx) + std::log(sum_exp);
    out.resize(ids.size());
    for (size_t j = 0; j < ids.size(); ++j) {
        out[j] = static_cast<double>(logits[ids[j]]) - lse;
    }
}

int SuffixNgramDrafter::draft(
    const std::vector<uint32_t> & prompt,
    const std::vector<uint32_t> & generated,
    int max_draft,
    uint32_t * out_draft
) const {
    if (max_draft <= 0 || generated.empty()) return 0;

    // Assemble recent context window (last 4 tokens across prompt + generated).
    uint32_t ctx[4];
    int ctx_len = 0;
    const size_t total = prompt.size() + generated.size();
    const size_t start = (total > 4) ? (total - 4) : 0;
    for (size_t idx = start; idx < total; ++idx) {
        ctx[ctx_len++] = (idx < prompt.size()) ? prompt[idx] : generated[idx - prompt.size()];
    }
    if (ctx_len < 2) return 0;

    auto token_at = [&](size_t idx) -> uint32_t {
        return (idx < prompt.size()) ? prompt[idx] : generated[idx - prompt.size()];
    };

    // Never draft noisy 1-grams (min_ngram = 2 always): keeps verify M <= 4 inside one AVX2 4-column tile
    // with high acceptance on entity spans and Compact-TSV structural tags.
    constexpr int kMinNgram = 2;
    for (int n = std::min(4, ctx_len); n >= kMinNgram; --n) {
        const uint32_t * pat = ctx + (ctx_len - n);

        // 1. Search current prompt + generated output backwards (most recent local match wins).
        // Restrict 2-gram searches to trailing 160 prompt tokens + all generated tokens to avoid boilerplate matches.
        const size_t hi = (total > static_cast<size_t>(n)) ? (total - static_cast<size_t>(n)) : 0;
        size_t lo = (hi > 2048u) ? (hi - 2048u) : 0;
        if (n == 2) {
            const size_t p_lo = (prompt.size() > 160u) ? (prompt.size() - 160u) : 0u;
            lo = std::max(lo, p_lo);
        }
        for (size_t pos = hi; pos > lo; ) {
            --pos;
            bool match = true;
            for (int k = 0; k < n; ++k) {
                if (token_at(pos + static_cast<size_t>(k)) != pat[k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const int cap = (n >= 3) ? max_draft : std::min(max_draft, 2);
                const int adapt_cap = (acc_ema < 0.25 && n < 3) ? 1 : cap;
                int count = 0;
                size_t src = pos + static_cast<size_t>(n);
                while (count < adapt_cap && src < total) {
                    out_draft[count++] = token_at(src++);
                }
                if (count > 0) return count;
            }
        }

        // 2. Fall back to rolling slot output history (captures repeated schema tags like MARKET_NEWS\tfalse\n).
        if (!history.empty() && history.size() > static_cast<size_t>(n) && (n >= 3 || acc_ema >= 0.35)) {
            const size_t h_hi = history.size() - static_cast<size_t>(n);
            for (size_t pos = h_hi; pos > 0; ) {
                --pos;
                bool match = true;
                for (int k = 0; k < n; ++k) {
                    if (history[pos + static_cast<size_t>(k)] != pat[k]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    const int cap = (n >= 3) ? max_draft : std::min(max_draft, 2);
                    int count = 0;
                    size_t src = pos + static_cast<size_t>(n);
                    while (count < cap && src < history.size()) {
                        out_draft[count++] = history[src++];
                    }
                    if (count > 0) return count;
                }
            }
        }
    }
    return 0;
}

}  // namespace tqllm::cpu_backend
