// Generic format-agnostic CPU-lane expert executor over HostExpertTier blocks (see host_tier_cpu_exec.hpp).
#include "host_tier_cpu_exec.hpp"

#include "debug.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define TQ_CPU_PAUSE() _mm_pause()
#else
#define TQ_CPU_PAUSE() std::this_thread::yield()
#endif

namespace tqllm {
namespace {

constexpr int kKqRows1 = 64;
constexpr int kKqRows3 = 128;
constexpr int kMaxKslice = 64;
constexpr int kMaxPoolThreads = 32;
constexpr int kSpinIters = 80000;

inline bool kslice_kh_ok(int kh) noexcept { return kh >= 4 && kh <= 6; }

enum class ProjKind : uint8_t { None, X3, KQuant, IqBank, Fitq2 };

struct ResolvedProj {
    ProjKind kind = ProjKind::None;
    uint32_t type = 0;       // resolved cpu_kquant type ID (KQuant) or GGUF type ID (IqBank)
    bool uses_q8 = false;    // consumes quantized Xq activations
    bool needs_qk = false;   // requires Q8_K K-order permutation (K4/K5/K6 only)
    int act_block = 256;     // Xq::block size when uses_q8 == true (32 or 256)
};

bool resolve_proj(uint32_t gguf_type, size_t w_bytes, size_t aux_bytes, int rows, int cols, ResolvedProj & out) {
    out = ResolvedProj{};
    if (rows <= 0 || cols <= 0 || w_bytes == 0) return false;
    if (gguf_type == GGML_X3) {
        if (aux_bytes != 0) return false;
        if (!cpu::x3_slot_size_ok(rows, cols, w_bytes)) return false;
        out.kind = ProjKind::X3;
        out.type = GGML_X3;
        return true;
    }
    if (gguf_type == GGML_FITQ2_EXPS) {
        if (aux_bytes != 0 || !cpu::fitq2_slot_size_ok(rows, cols, w_bytes)) return false;
        out.kind = ProjKind::Fitq2;
        out.type = GGML_FITQ2_EXPS;
        return true;
    }
    if (aux_bytes > 0) {
        uint32_t kt = 0;
        if (gguf_type == GGML_Q4_K) kt = cpu::kK4;
        else if (gguf_type == GGML_Q5_K) kt = cpu::kK5;
        else if (gguf_type == GGML_Q6_K) kt = cpu::kK6;
        else if (gguf_type == GGML_Q8_0) kt = cpu::kQ8e;
        else if (gguf_type == GGML_MXFP4) kt = cpu::kMxfp4Split;
        if (kt != 0 && cpu::kq_supported(kt)) {
            const int64_t rb = cpu::kq_row_bytes(kt, cols);
            const int64_t ab = cpu::kq_aux_row_bytes(kt, cols);
            if (rb > 0 && size_t(rb) * size_t(rows) == w_bytes && size_t(ab) * size_t(rows) == aux_bytes) {
                out.kind = ProjKind::KQuant;
                out.type = kt;
                out.uses_q8 = true;
                out.needs_qk = cpu::kq_needs_qk(kt);
                out.act_block = cpu::kq_act_block(kt);
                return true;
            }
            return false;
        }
        if (cpu::iq_bank_supported(gguf_type)) {
            const int64_t rb = cpu::iq_bank_row_bytes(gguf_type, cols);
            const int64_t ab = cpu::iq_bank_aux_row_bytes(gguf_type, cols);
            if (rb > 0 && size_t(rb) * size_t(rows) == w_bytes && size_t(ab) * size_t(rows) == aux_bytes) {
                out.kind = ProjKind::IqBank;
                out.type = gguf_type;
                out.uses_q8 = cpu::iq_bank_q8_supported(gguf_type);
                out.act_block = out.uses_q8 ? cpu::iq_bank_q8_act_block(gguf_type) : 256;
                return true;
            }
        }
        return false;
    }
    if (!cpu::kq_gguf_supported(gguf_type) || !cpu::kq_supported(gguf_type)) return false;
    const int64_t rb = cpu::kq_row_bytes(gguf_type, cols);
    if (rb <= 0 || size_t(rb) * size_t(rows) != w_bytes) return false;
    out.kind = ProjKind::KQuant;
    out.type = gguf_type;
    out.uses_q8 = true;
    out.needs_qk = cpu::kq_needs_qk(gguf_type);
    out.act_block = cpu::kq_act_block(gguf_type);
    return true;
}

bool resolve_layer(const HostTierCpuLayerDesc & desc, int hidden, int ff,
                   ResolvedProj & rg, ResolvedProj & ru, ResolvedProj & rd) {
    bool ok_g = false;
    if (desc.activation == HostTierMoeAct::ClampedReluSqr) {
        if (desc.piece[0] != 0 || desc.piece[1] != 0) return false;
        rg = ResolvedProj{ProjKind::None, 0};
        ok_g = true;
    } else {
        ok_g = resolve_proj(desc.gate_type, desc.piece[0], desc.piece[1], ff, hidden, rg);
    }
    const bool ok = ok_g &&
                    resolve_proj(desc.up_type, desc.piece[2], desc.piece[3], ff, hidden, ru) &&
                    resolve_proj(desc.down_type, desc.piece[4], desc.piece[5], hidden, ff, rd);
    if (!ok) return false;
    const bool any_f2 = (rg.kind == ProjKind::Fitq2 || ru.kind == ProjKind::Fitq2 || rd.kind == ProjKind::Fitq2);
    if (any_f2 && (ru.kind != ProjKind::Fitq2 || rd.kind != ProjKind::Fitq2 ||
                   (rg.kind != ProjKind::None && rg.kind != ProjKind::Fitq2))) {
        return false;
    }
    if (desc.down_col_major) {
        if (desc.activation != HostTierMoeAct::ClampedReluSqr || rd.kind != ProjKind::KQuant ||
            rd.type != cpu::kMxfp4Split || (hidden & 31) != 0 || (ff & 31) != 0) {
            return false;
        }
    }
    return true;
}

bool is_uniform_x3_kslice_layer(const HostTierCpuLayerDesc & desc, int hidden, int ff) {
    if (desc.down_col_major) return false;
    auto ok_proj = [](uint32_t ty, size_t wb, size_t ab, int r, int c) {
        return ty == GGML_X3 && ab == 0 && kslice_kh_ok(cpu::x3_body_kh(r, c, wb));
    };
    if (!ok_proj(desc.up_type, desc.piece[2], desc.piece[3], ff, hidden) ||
        !ok_proj(desc.down_type, desc.piece[4], desc.piece[5], hidden, ff)) {
        return false;
    }
    if (desc.activation == HostTierMoeAct::SwiGLU)
        return ok_proj(desc.gate_type, desc.piece[0], desc.piece[1], ff, hidden);
    return desc.activation == HostTierMoeAct::ClampedReluSqr && desc.piece[0] == 0 && desc.piece[1] == 0;
}

int proj_vec_width(const ResolvedProj & rp, size_t w_bytes, int rows, int cols) {
    if (rp.kind == ProjKind::Fitq2) return 4;
    if (rp.kind == ProjKind::X3) {
        return kslice_kh_ok(cpu::x3_body_kh(rows, cols, w_bytes)) ? 6 : 5;
    }
    if (rp.kind == ProjKind::IqBank) return 6;
    if (rp.type == cpu::kK4 || rp.type == cpu::kK5 || rp.type == cpu::kK6) return 1;
    if (rp.type == GGML_MXFP4 || rp.type == cpu::kMxfp4Split) return 6;
    if (rp.type == GGML_Q8_0 || rp.type == cpu::kQ8e) return 4;
    return 8;
}

inline uint16_t f2bf(float v) {  // round-to-nearest-even FP32 -> BF16
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float bf_round(float v) {
    const uint32_t u = uint32_t(f2bf(v)) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

inline void swiglu_range(const float * gate, const float * up, float * dst, int n, float limit) {
    for (int j = 0; j < n; ++j) {
        float gv = bf_round(gate[j]);
        float uv = bf_round(up[j]);
        if (limit > 1e-6f) {
            gv = std::min(gv, limit);
            uv = std::clamp(uv, -limit, limit);
        }
        dst[j] = gv / (1.0f + std::exp(-gv)) * uv;
    }
}

inline void clamped_relu_sqr_scalar(const float * up, float * dst, int n, float rclamp) {
    for (int j = 0; j < n; ++j) {
        const float uv = bf_round(up[j]);
        if (!(uv > 0.0f)) {
            dst[j] = 0.0f;
        } else {
            const float c = (rclamp > 0.0f) ? (rclamp * std::tanh(uv / rclamp)) : uv;
            dst[j] = c * c;
        }
    }
}

#if defined(__x86_64__) && !defined(_MSC_VER)
__attribute__((target("avx2"), always_inline))
inline __m256i f2bf_cvt8_avx2(__m256i u, __m256i exp_mask, __m256i low_mask, __m256i round_base,
                              __m256i one, __m256i qnan_bit, __m256i zero) {
    const __m256i is_spec = _mm256_cmpeq_epi32(_mm256_and_si256(u, exp_mask), exp_mask);
    const __m256i is_nan = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(u, low_mask), zero), is_spec);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
    const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(round_base, lsb)), 16);
    const __m256i spec_val = _mm256_or_si256(_mm256_srli_epi32(u, 16), _mm256_and_si256(is_nan, qnan_bit));
    return _mm256_blendv_epi8(rounded, spec_val, is_spec);
}

__attribute__((target("avx2,fma")))
void clamped_relu_sqr_avx2(const float * up, float * dst, int n, float rclamp) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i low_mask = _mm256_set1_epi32(0x0000FFFF);
    const __m256i round_base = _mm256_set1_epi32(0x00007FFF);
    const __m256i one_i = _mm256_set1_epi32(1);
    const __m256i qnan_bit = _mm256_set1_epi32(0x0040);
    const __m256i zero_i = _mm256_setzero_si256();
    const __m256 zero_f = _mm256_setzero_ps();
    const __m256 one_f = _mm256_set1_ps(1.0f);
    const __m256 clamp_v = _mm256_set1_ps(rclamp);
    const __m256 inv_clamp = _mm256_set1_ps(rclamp > 0.0f ? (1.0f / rclamp) : 0.0f);
    const __m256 max_t = _mm256_set1_ps(10.0f);
    const __m256 small_thresh = _mm256_set1_ps(1e-3f);
    const __m256 neg2 = _mm256_set1_ps(-2.0f);
    const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2 = _mm256_set1_ps(0.6931471805599453f);
    const __m256 c5 = _mm256_set1_ps(1.0f / 120.0f);
    const __m256 c4 = _mm256_set1_ps(1.0f / 24.0f);
    const __m256 c3 = _mm256_set1_ps(1.0f / 6.0f);
    const __m256 c2 = _mm256_set1_ps(0.5f);
    const __m256i bias = _mm256_set1_epi32(127);

    int j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(up + j));
        const __m256i bf16 = f2bf_cvt8_avx2(raw, exp_mask, low_mask, round_base, one_i, qnan_bit, zero_i);
        const __m256 uv = _mm256_castsi256_ps(_mm256_slli_epi32(bf16, 16));
        const __m256 pos_mask = _mm256_cmp_ps(uv, zero_f, _CMP_GT_OQ);
        if (_mm256_movemask_ps(pos_mask) == 0) {
            _mm256_storeu_ps(dst + j, zero_f);
            continue;
        }
        __m256 c = uv;
        if (rclamp > 0.0f) {
            const __m256 t = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(uv, inv_clamp), zero_f), max_t);
            const __m256 z = _mm256_mul_ps(neg2, t);
            const __m256 kf = _mm256_round_ps(_mm256_mul_ps(z, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 r = _mm256_fnmadd_ps(kf, ln2, z);
            __m256 p = _mm256_fmadd_ps(c5, r, c4);
            p = _mm256_fmadd_ps(p, r, c3);
            p = _mm256_fmadd_ps(p, r, c2);
            p = _mm256_fmadd_ps(p, r, one_f);
            p = _mm256_fmadd_ps(p, r, one_f);
            const __m256i ki = _mm256_cvtps_epi32(kf);
            const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, bias), 23));
            const __m256 em2x = _mm256_mul_ps(p, pow2);
            __m256 th = _mm256_div_ps(_mm256_sub_ps(one_f, em2x), _mm256_add_ps(one_f, em2x));
            th = _mm256_blendv_ps(th, t, _mm256_cmp_ps(t, small_thresh, _CMP_LT_OQ));
            c = _mm256_mul_ps(clamp_v, th);
        }
        const __m256 sq = _mm256_mul_ps(c, c);
        _mm256_storeu_ps(dst + j, _mm256_and_ps(sq, pos_mask));
    }
    if (j < n) clamped_relu_sqr_scalar(up + j, dst + j, n - j, rclamp);
}

__attribute__((target("avx2")))
void f2bf_row_avx2(const float * src, uint16_t * dst, int n) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i low_mask = _mm256_set1_epi32(0x0000FFFF);
    const __m256i round_base = _mm256_set1_epi32(0x00007FFF);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i qnan_bit = _mm256_set1_epi32(0x0040);
    const __m256i zero = _mm256_setzero_si256();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i b0 = f2bf_cvt8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i)),
                                          exp_mask, low_mask, round_base, one, qnan_bit, zero);
        const __m256i b1 = f2bf_cvt8_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i + 8)),
                                          exp_mask, low_mask, round_base, one, qnan_bit, zero);
        const __m256i packed = _mm256_packus_epi32(b0, b1);
        const __m256i ordered = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), ordered);
    }
    for (; i < n; ++i) dst[i] = f2bf(src[i]);
}
#endif

inline void clamped_relu_sqr_range(const float * up, float * dst, int n, float rclamp) {
#if defined(__x86_64__) && !defined(_MSC_VER)
    static const bool avx2_fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (avx2_fma && n >= 8) {
        clamped_relu_sqr_avx2(up, dst, n, rclamp);
        return;
    }
#endif
    clamped_relu_sqr_scalar(up, dst, n, rclamp);
}

inline void f2bf_row(const float * src, uint16_t * dst, int n) {
#if defined(__x86_64__) && !defined(_MSC_VER)
    static const bool avx2 = __builtin_cpu_supports("avx2");
    if (avx2 && n >= 16) {
        f2bf_row_avx2(src, dst, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) dst[i] = f2bf(src[i]);
}

int detect_smt_factor() {
#if defined(__linux__)
    std::ifstream f("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list");
    std::string line;
    if (std::getline(f, line) && !line.empty()) {
        int count = 0;
        size_t pos = 0;
        while (pos < line.size()) {
            size_t end = line.find(',', pos);
            if (end == std::string::npos) end = line.size();
            const std::string tok = line.substr(pos, end - pos);
            const size_t dash = tok.find('-');
            if (dash != std::string::npos) {
                const int lo = std::atoi(tok.substr(0, dash).c_str());
                const int hi = std::atoi(tok.substr(dash + 1).c_str());
                if (hi >= lo) count += (hi - lo + 1);
            } else if (!tok.empty()) {
                ++count;
            }
            pos = end + 1;
        }
        if (count >= 1 && count <= 4) return count;
    }
#endif
    return 1;
}

// Discover allowed logical CPUs ordered 1-per-physical-core first (P-cores before E-cores by max freq),
// followed by SMT siblings. Also returns the (pkg, core) key per logical CPU so callers can detect
// physical-core collisions with pinned workers in O(1) via sched_getcpu().
std::vector<int> discover_cpu_pin_order(int & out_phys_count,
                                        std::vector<std::pair<int, int>> * out_core_of_cpu = nullptr) {
    out_phys_count = 0;
    if (out_core_of_cpu) out_core_of_cpu->clear();
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed) != 0 &&
        sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return {};
    }
    struct Entry { int cpu = 0, pkg = 0, core = 0, l3 = 0; uint64_t khz = 0; };
    auto read_u64 = [](const std::string & path, uint64_t & v) -> bool {
        std::ifstream f(path);
        return bool(f >> v);
    };
    std::map<std::pair<int, int>, std::vector<Entry>> by_core;
    int max_cpu = -1;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        Entry e{cpu, 0, cpu, 0, 0};
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        uint64_t v = 0;
        if (read_u64(base + "/topology/physical_package_id", v)) e.pkg = int(v);
        if (read_u64(base + "/topology/core_id", v)) e.core = int(v);
        e.l3 = e.pkg;
        for (int ci = 0; ci <= 4; ++ci) {
            const std::string cdir = base + "/cache/index" + std::to_string(ci);
            uint64_t lvl = 0;
            if (read_u64(cdir + "/level", lvl) && lvl == 3) {
                int64_t cid = -1;
                std::ifstream cf(cdir + "/id");
                if ((cf >> cid) && cid >= 0) e.l3 = int(cid);
                break;
            }
        }
        if (read_u64(base + "/cpufreq/cpuinfo_max_freq", v) && v > 0) e.khz = v;
        else if (read_u64(base + "/cpufreq/base_frequency", v) && v > 0) e.khz = v;
        by_core[{e.pkg, e.core}].push_back(e);
        if (cpu > max_cpu) max_cpu = cpu;
    }
    if (out_core_of_cpu && max_cpu >= 0) {
        out_core_of_cpu->assign(size_t(max_cpu + 1), {-1, -1});
        for (const auto & [k, grp] : by_core)
            for (const auto & e : grp) (*out_core_of_cpu)[size_t(e.cpu)] = k;
    }
    std::vector<Entry> primary, smt;
    primary.reserve(by_core.size());
    for (auto & [k, grp] : by_core) {
        (void) k;
        std::sort(grp.begin(), grp.end(), [](const Entry & a, const Entry & b) { return a.cpu < b.cpu; });
        primary.push_back(grp.front());
        for (size_t i = 1; i < grp.size(); ++i) smt.push_back(grp[i]);
    }
    // Round-robin interleave across L3/CCD domains strictly within each (frequency tier, socket) so
    // partial thread caps and sub-thread-count waves balance fabric bandwidth across a socket's CCDs
    // without crossing NUMA sockets (no-op on single-L3 CPUs).
    auto interleave_by_l3 = [](std::vector<Entry> & list) {
        std::sort(list.begin(), list.end(), [](const Entry & a, const Entry & b) {
            if (a.khz != b.khz) return a.khz > b.khz;
            if (a.pkg != b.pkg) return a.pkg < b.pkg;
            if (a.l3 != b.l3) return a.l3 < b.l3;
            return a.cpu < b.cpu;
        });
        std::vector<Entry> out;
        out.reserve(list.size());
        for (size_t i = 0; i < list.size();) {
            size_t j = i + 1;
            while (j < list.size() && list[j].khz == list[i].khz && list[j].pkg == list[i].pkg) ++j;
            std::vector<std::pair<size_t, size_t>> runs;
            for (size_t k = i; k < j;) {
                size_t end = k + 1;
                while (end < j && list[end].l3 == list[k].l3) ++end;
                runs.push_back({k, end});
                k = end;
            }
            bool any = true;
            while (any) {
                any = false;
                for (auto & [cur, end] : runs) {
                    if (cur < end) {
                        out.push_back(list[cur++]);
                        any = true;
                    }
                }
            }
            i = j;
        }
        list = std::move(out);
    };
    interleave_by_l3(primary);
    interleave_by_l3(smt);
    out_phys_count = int(primary.size());
    std::vector<int> order;
    order.reserve(primary.size() + smt.size());
    for (const auto & e : primary) order.push_back(e.cpu);
    for (const auto & e : smt) order.push_back(e.cpu);
    return order;
#else
    return {};
#endif
}

inline void pin_this_thread(int cpu) noexcept {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void) cpu;
#endif
}

inline bool pin_thread_save(int cpu, unsigned char * prev_mask, size_t prev_cap) noexcept {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE || !prev_mask || prev_cap < sizeof(cpu_set_t)) return false;
    cpu_set_t prev;
    CPU_ZERO(&prev);
    if (pthread_getaffinity_np(pthread_self(), sizeof(prev), &prev) != 0) return false;
    if (CPU_COUNT(&prev) == 1 && CPU_ISSET(cpu, &prev)) return false;
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpu, &one);
    if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) != 0) return false;
    std::memcpy(prev_mask, &prev, sizeof(prev));
    return true;
#else
    (void) cpu;
    (void) prev_mask;
    (void) prev_cap;
    return false;
#endif
}

inline void restore_thread_affinity(const unsigned char * prev_mask, size_t prev_cap) noexcept {
#if defined(__linux__)
    if (!prev_mask || prev_cap < sizeof(cpu_set_t)) return;
    cpu_set_t prev;
    std::memcpy(&prev, prev_mask, sizeof(prev));
    (void) pthread_setaffinity_np(pthread_self(), sizeof(prev), &prev);
#else
    (void) prev_mask;
    (void) prev_cap;
#endif
}

inline int resolve_layer_ff(const HostTierCpuLayerDesc & desc, int max_ff) noexcept {
    if (desc.ff < 0 || max_ff < 0) return 0;
    if (desc.ff > 0 && max_ff > 0 && desc.ff > max_ff) return 0;
    const int f = desc.ff > 0 ? desc.ff : max_ff;
    return (f > 0 && (f % 32) == 0) ? f : 0;
}

template <class GetX, class GetY>
void run_kq_rows(uint32_t type, const uint8_t * W, const uint8_t * A, int cols,
                 int r0, int r1, int nt, GetX && get_x, GetY && get_y) {
    if (type == cpu::kMxfp4Split && A && (cols & 255) == 0) {
        const cpu::Xq * xs[HostTierCpuExec::kMaxTokens];
        float * ys[HostTierCpuExec::kMaxTokens];
        for (int k0 = 0; k0 < nt; k0 += HostTierCpuExec::kMaxTokens) {
            const int m = std::min(HostTierCpuExec::kMaxTokens, nt - k0);
            for (int j = 0; j < m; ++j) {
                xs[j] = get_x(k0 + j);
                ys[j] = get_y(k0 + j);
            }
            cpu::mxfp4_split_matmul_fma(W, A, cols, xs, m, r0, r1, ys);
        }
        return;
    }
    if (nt > 1) {
        const cpu::Xq * xs[HostTierCpuExec::kMaxTokens];
        float * ys[HostTierCpuExec::kMaxTokens];
        for (int k0 = 0; k0 < nt; k0 += HostTierCpuExec::kMaxTokens) {
            const int m = std::min(HostTierCpuExec::kMaxTokens, nt - k0);
            for (int j = 0; j < m; ++j) {
                xs[j] = get_x(k0 + j);
                ys[j] = get_y(k0 + j);
            }
            cpu::kq_matmul(type, W, A, cols, xs, m, r0, r1, ys);
        }
        return;
    }
    cpu::kq_matvec(type, W, A, cols, *get_x(0), r0, r1, get_y(0));
}

template <class GetXq, class GetXf, class GetY>
void run_iq_bank_rows(const ResolvedProj & rp, const uint8_t * W, const uint8_t * A, int cols,
                      int r0, int r1, int nt, GetXq && get_xq, GetXf && get_xf, GetY && get_y) {
    float * yp[HostTierCpuExec::kMaxTokens];
    for (int k = 0; k < nt; ++k) yp[k] = get_y(k);
    if (rp.uses_q8) {
        const cpu::Xq * xqp[HostTierCpuExec::kMaxTokens];
        for (int k = 0; k < nt; ++k) xqp[k] = get_xq(k);
        cpu::iq_bank_matmul_q8(rp.type, W, A, cols, xqp, nt, r0, r1, yp);
    } else {
        const float * xp[HostTierCpuExec::kMaxTokens];
        for (int k = 0; k < nt; ++k) xp[k] = get_xf(k);
        cpu::iq_bank_matmul(rp.type, W, A, cols, xp, nt, r0, r1, yp);
    }
}

}  // namespace

int HostTierCpuExec::default_threads() {
    if (debug_on("moe_cpu_threads")) {
        const int n = debug_int("moe_cpu_threads");
        return std::clamp(n, 0, kMaxPoolThreads);
    }
    int phys = 0;
    (void) discover_cpu_pin_order(phys);
    if (phys <= 0) {
        const int hw = std::max(1, int(std::thread::hardware_concurrency()));
        const int smt = detect_smt_factor();
        phys = std::max(1, hw / smt);
    }
    return std::clamp(phys, 1, kMaxPoolThreads);
}

bool HostTierCpuExec::supports_layer(const HostTierCpuLayerDesc & desc, int hidden, int ff) {
    const int f = resolve_layer_ff(desc, ff);
    if (f <= 0) return false;
    ResolvedProj rg, ru, rd;
    return resolve_layer(desc, hidden, f, rg, ru, rd);
}

namespace {

inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            u = sign | (uint32_t(e + 127) << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

#if defined(__x86_64__) && !defined(_MSC_VER)
__attribute__((target("avx,f16c")))
void f16_to_f32_f16c(const uint16_t * src, float * dst, size_t count) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(v));
    }
    for (; i < count; ++i) dst[i] = fp16_bits_to_f32(src[i]);
}
#endif

}  // namespace

void HostTierCpuExec::f16_to_f32(const uint16_t * src, float * dst, size_t count) {
#if defined(__x86_64__) && !defined(_MSC_VER)
    static const bool has_f16c = __builtin_cpu_supports("avx") && __builtin_cpu_supports("f16c");
    if (has_f16c) {
        f16_to_f32_f16c(src, dst, count);
        return;
    }
#endif
    for (size_t i = 0; i < count; ++i) dst[i] = fp16_bits_to_f32(src[i]);
}

HostTierCpuExec::HostTierCpuExec(int hidden, int ff, int threads)
    : H_(hidden), F_(ff), threads_(std::clamp(threads, 1, kMaxPoolThreads)) {
    if (H_ <= 0 || F_ <= 0 || (H_ % 32) != 0 || (F_ % 32) != 0)
        throw std::invalid_argument("HostTierCpuExec: invalid hidden/ff shape");
    if (threads_ >= 2) {
        int phys_count = 0;
        std::vector<std::pair<int, int>> core_of_cpu;
        auto order = discover_cpu_pin_order(phys_count, &core_of_cpu);
        if (int(order.size()) >= threads_) {
            pin_cpus_ = std::move(order);
            if (!core_of_cpu.empty()) {
                worker_core_cpu_.assign(core_of_cpu.size(), 0u);
                const std::pair<int, int> caller_core =
                    size_t(pin_cpus_[0]) < core_of_cpu.size() ? core_of_cpu[size_t(pin_cpus_[0])] : std::make_pair(-1, -1);
                for (int w = 1; w < threads_; ++w) {
                    const int wcpu = pin_cpus_[size_t(w)];
                    if (wcpu < 0 || size_t(wcpu) >= core_of_cpu.size()) continue;
                    const auto wcore = core_of_cpu[size_t(wcpu)];
                    if (wcore.first < 0 || wcore == caller_core) continue;
                    for (size_t c = 0; c < core_of_cpu.size(); ++c)
                        if (core_of_cpu[c] == wcore) worker_core_cpu_[c] = 1u;
                }
            }
        }
    }
    const int n_bg = threads_ - 1;
    wsync_.reserve(size_t(n_bg));
    for (int w = 0; w < n_bg; ++w) wsync_.push_back(std::make_unique<WorkerSync>());
    workers_.reserve(size_t(n_bg));
    try {
        for (int w = 0; w < n_bg; ++w) {
            const int pin_cpu = !pin_cpus_.empty() ? pin_cpus_[size_t(w + 1)] : -1;
            WorkerSync * ws = wsync_[size_t(w)].get();
            workers_.emplace_back([this, pin_cpu, ws] {
                pin_this_thread(pin_cpu);
                uint64_t seen = 0;
                int spins = 0;
                for (;;) {
                    while (ws->gen.load(std::memory_order_acquire) == seen) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        if (!park_requested_.load(std::memory_order_acquire) &&
                            !ws->park.load(std::memory_order_acquire) && spins < kSpinIters) {
                            ++spins;
                            TQ_CPU_PAUSE();
                        } else {
                            std::unique_lock<std::mutex> lk(ws->mu);
                            ws->sleeping.store(true, std::memory_order_seq_cst);
                            ws->cv.wait(lk, [&] {
                                return stop_.load(std::memory_order_acquire) ||
                                       ws->gen.load(std::memory_order_seq_cst) != seen;
                            });
                            ws->sleeping.store(false, std::memory_order_relaxed);
                            if (stop_.load(std::memory_order_acquire)) return;
                            spins = 0;
                        }
                    }
                    seen = ws->gen.load(std::memory_order_acquire);
                    const int total = stage_items_;
                    const auto * fn = stage_fn_;
                    for (int item; (item = next_item_.fetch_add(1, std::memory_order_relaxed)) < total;) {
                        try {
                            (*fn)(item);
                        } catch (...) {
                            std::lock_guard<std::mutex> g(err_mu_);
                            if (!stage_err_) stage_err_ = std::current_exception();
                        }
                    }
                    spins = 0;
                    workers_done_.fetch_add(1, std::memory_order_release);
                }
            });
        }
    } catch (...) {
        stop_.store(true, std::memory_order_seq_cst);
        for (auto & ws : wsync_) {
            std::lock_guard<std::mutex> lk(ws->mu);
            ws->cv.notify_one();
        }
        for (auto & t : workers_) {
            if (t.joinable()) t.join();
        }
        throw;
    }
}

HostTierCpuExec::~HostTierCpuExec() noexcept {
    // Join async coordinator BEFORE stopping worker pool (async_thread_ dispatches to workers_).
    if (async_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            async_stop_ = true;
        }
        async_cv_.notify_all();
        async_thread_.join();
    }
    stop_.store(true, std::memory_order_seq_cst);
    for (auto & ws : wsync_) {
        std::lock_guard<std::mutex> lk(ws->mu);
        ws->cv.notify_one();
    }
    for (auto & t : workers_) {
        if (t.joinable()) t.join();
    }
}

void HostTierCpuExec::park() noexcept {
    park_requested_.store(true, std::memory_order_release);
}

HostTierCpuExec::ScopedCallerPin::ScopedCallerPin(const HostTierCpuExec * exec) noexcept {
#if defined(__linux__)
    static_assert(sizeof(cpu_set_t) <= sizeof(prev_mask_), "ScopedCallerPin mask buffer too small");
#endif
    if (exec) active_ = pin_thread_save(exec->caller_pin_cpu(), prev_mask_, sizeof(prev_mask_));
}

HostTierCpuExec::ScopedCallerPin::~ScopedCallerPin() noexcept {
    if (active_) restore_thread_affinity(prev_mask_, sizeof(prev_mask_));
}

HostTierCpuWidths HostTierCpuWidths::of(const std::vector<uint8_t> & up, const std::vector<uint8_t> & down) {
    HostTierCpuWidths w;
    std::vector<std::array<uint8_t, 2>> e;
    for (size_t i = 0; i < std::min(up.size(), down.size()); ++i) e.push_back({up[i], down[i]});
    if (e.empty()) return w;
    std::sort(e.begin(), e.end(), [](const auto & a, const auto & b) {
        return std::make_tuple(a[0] + a[1], a[0]) < std::make_tuple(b[0] + b[1], b[0]);
    });
    for (size_t i = 0; i < size_t(kCount); ++i) w.up_down[i] = e[(2 * i + 1) * e.size() / (2 * size_t(kCount))];
    return w;
}

HostTierCpuTiming HostTierCpuExec::calibrate(const HostTierCpuLayerDesc & desc) {
    if (async_active_) throw std::logic_error("HostTierCpuExec: calibrate while async job is active");
    HostTierCpuTiming out{};
    const int F = resolve_layer_ff(desc, F_);
    if (F <= 0) return out;
    ResolvedProj rg, ru, rd;
    if (!resolve_layer(desc, H_, F, rg, ru, rd)) return out;
    size_t total_b = 0;
    for (size_t i = 0; i < 6; ++i) total_b += desc.piece[i];
    if (total_b == 0) return out;

    const int vec_w_d = desc.down_col_major ? cpu::SparseMxfp4Act::kMaxN : proj_vec_width(rd, desc.piece[4], H_, F);
    const int vec_w_ud = std::min(proj_vec_width(ru, desc.piece[2], F, H_), vec_w_d);
    const int vec_w = (rg.kind == ProjKind::None)
                          ? vec_w_ud
                          : std::min(vec_w_ud, proj_vec_width(rg, desc.piece[0], F, H_));
    const int m_hi = std::min(vec_w > 1 ? 4 : 2, kMaxTokens);

    // Cycle a ring exceeding L3 (>= 160 MiB for real-sized experts) at ne = 2 so calibration reflects
    // steady-state cold-RAM bandwidth and multi-expert parallel efficiency rather than L3-hot single-expert latency.
    const size_t min_ring = (total_b >= (size_t(1) << 20)) ? (size_t(160) << 20) : (size_t(4) * total_b);
    constexpr int kCalNe = 2;
    // Padded slots: ring experts 2i and 2i + 1 have the widths of representative expert i, so one run measures one width pair.
    const int n_ring = desc.widths.any() ? kCalNe * HostTierCpuWidths::kCount
                                         : std::clamp(int((min_ring + total_b - 1) / total_b), 4, 24);
    std::vector<char> ring(size_t(n_ring) * total_b, 0);
    // Touch every 4 KiB page so OS allocates distinct physical pages instead of sharing the zero page,
    // while keeping values valid and denormal/NaN-free across all formats (MXFP4 E8M0=127 -> 0.5f normal).
    for (size_t p = 0; p < ring.size(); p += 4096) {
        ring[p] = 1;
        ring[p] = 0;
    }
    const ResolvedProj rps[3] = {rg, ru, rd};
    for (int e = 0; e < n_ring; ++e) {
        size_t off = size_t(e) * total_b;
        for (int p = 0; p < 3; ++p) {
            const size_t wb = desc.piece[size_t(2 * p)];
            const size_t ab = desc.piece[size_t(2 * p + 1)];
            if (rps[p].kind == ProjKind::Fitq2 && wb > 0) {
                const int rows_p = (p == 2 ? H_ : F), cols_p = (p == 2 ? F : H_);
                cpu::fitq2_seed_cal_slot(ring.data() + off, wb, rows_p, cols_p, e * 3 + p);
            } else if (rps[p].kind == ProjKind::KQuant && rps[p].type == cpu::kMxfp4Split && ab > 0) {
                if (desc.down_col_major && desc.activation == HostTierMoeAct::ClampedReluSqr) {
                    if (p == 1) {
                        // Seed ~75% ClampedReluSqr sparsity (25% positive rows, 75% negative rows) so sparse
                        // down calibration measures realistic NemoChonk active-column density instead of 100% zeros.
                        const size_t rb = size_t(H_ >> 1);
                        for (int r = 0; r < F; ++r) {
                            std::memset(ring.data() + off + size_t(r) * rb, (r & 3) == 0 ? 0x11 : 0x99, rb);
                        }
                    } else if (p == 2) {
                        std::memset(ring.data() + off, 0x37, wb);
                    }
                }
                std::memset(ring.data() + off + wb, 127, ab);
            } else if (rps[p].kind == ProjKind::KQuant && rps[p].type == GGML_MXFP4) {
                for (size_t b = 0; b + 17 <= wb; b += 17) ring[off + b] = char(127);
            } else if (rps[p].kind == ProjKind::X3 && wb > 0) {
                const size_t rows_p = size_t(p == 2 ? H_ : F);
                const size_t cols_p = size_t(p == 2 ? F : H_);
                if (const uint32_t most = x3_padded_slot_words(int(rows_p), int(cols_p), wb)) {
                    const uint32_t kh = std::min<uint32_t>(
                        most / 8u, desc.widths.any() ? desc.widths.up_down[size_t(e / kCalNe)][p == 2 ? 1 : 0] : most / 8u);
                    const X3Record rec = x3_record_make(uint32_t(rows_p), uint32_t(cols_p), 8u * kh, X3_CODEC_MUL1);
                    std::memcpy(ring.data() + off, &rec, sizeof rec);
                }
                cpu::X3BodyView v;
                if (cpu::x3_body_parse(ring.data() + off, wb, int(rows_p), int(cols_p), v)) {
                    const size_t tb = x3_trellis_bytes(v.rows, v.cols, uint32_t(8 * v.kh));
                    char * dst_t = reinterpret_cast<char *>(const_cast<uint16_t *>(v.trellis));
                    const size_t seed_n = std::min<size_t>(tb, 4096u);
                    for (size_t i = 0; i < seed_n; ++i)
                        dst_t[i] = char(uint8_t(((i * 131u + size_t(e) * 37u + 17u) ^ (i >> 5)) & 0xffu));
                    for (size_t pos = seed_n; pos < tb; pos += seed_n) {
                        std::memcpy(dst_t + pos, dst_t, std::min(seed_n, tb - pos));
                    }
                    // Alternating +/-0.5f FP16 scales keep Hadamard inputs/outputs zero-mean and dense.
                    const uint16_t h_pos = 0x3800u, h_neg = 0xB800u;
                    char * sc = reinterpret_cast<char *>(const_cast<uint16_t *>(v.suh));  // svh follows it
                    const size_t n_sc = rows_p + cols_p;
                    for (size_t i = 0; i < n_sc; ++i) {
                        const uint16_t hv = ((i + size_t(e)) & 1u) ? h_neg : h_pos;
                        std::memcpy(sc + i * 2u, &hv, 2u);
                    }
                }
            } else if ((rps[p].kind == ProjKind::IqBank || rps[p].kind == ProjKind::KQuant) && wb > 0) {
                // Seed non-zero normal scales and dense pseudo-random quants so dynamic d==0 / xd==0 skips do not
                // short-circuit calibration and inflate measured CPU bandwidth.
                char * dst_w = ring.data() + off;
                const size_t seed_n = std::min<size_t>(wb, 4096u);
                if (ab > 0) {
                    for (size_t i = 0; i < seed_n; ++i)
                        dst_w[i] = char(uint8_t(((i * 131u + size_t(e) * 37u + 17u) ^ (i >> 5)) & 0xffu));
                    for (size_t pos = seed_n; pos < wb; pos += seed_n)
                        std::memcpy(dst_w + pos, dst_w, std::min(seed_n, wb - pos));
                    std::memset(ring.data() + off + wb, 0x34, ab);
                } else {
                    // Unsplit KQuant: bytes in [0x24..0x3B] keep every embedded FP16 d/dmin positive, normal, non-zero.
                    for (size_t i = 0; i < seed_n; ++i)
                        dst_w[i] = char(uint8_t(0x24u + (((i * 131u + size_t(e) * 37u + 17u) ^ (i >> 5)) % 24u)));
                    for (size_t pos = seed_n; pos < wb; pos += seed_n)
                        std::memcpy(dst_w + pos, dst_w, std::min(seed_n, wb - pos));
                }
            }
            off += wb + ab;
        }
    }
    std::vector<float> x(size_t(m_hi) * size_t(H_), 0.0f);
    // Full-period xorshift32 zero-mean input ensures H128(x * suh) is dense across all 128 frequencies
    // (periodic inputs collapse to sparse Hadamard spectra and falsely trigger zero-slice skipping).
    uint32_t xs = 0x9E3779B9u;
    for (int t = 0; t < m_hi; ++t) {
        for (int i = 0; i < H_; ++i) {
            xs ^= xs << 13;
            xs ^= xs >> 17;
            xs ^= xs << 5;
            const float v = (float(int32_t(xs & 0xFFFFu) - 32768) / 32768.0f) * 0.1f;
            x[size_t(t) * size_t(H_) + size_t(i)] = (v == 0.0f) ? 0.001f : v;
        }
    }
    std::vector<uint16_t> y(size_t(kCalNe * m_hi) * size_t(H_), 0);
    const ScopedCallerPin pin(this);
    int cursor = 0;
    auto measure_m = [&](int m) -> double {
        auto run_one = [&] {
            HostTierCpuAssignment asgs[kCalNe * 4];
            int row = 0;
            for (int e = 0; e < kCalNe; ++e) {
                const int eid = (cursor++) % n_ring;
                const char * blk = ring.data() + size_t(eid) * total_b;
                for (int t = 0; t < m; ++t) asgs[row] = {t, row, eid, blk}, ++row;
            }
            run_impl(desc, x.data(), m, asgs, row, y.data());
        };
        for (int w = 0; w < 8; ++w) run_one();  // warm up CPU frequency, thread placement, and caches
        if (desc.widths.any()) {  // the median run of every width pair, then their mean
            constexpr int kReps = 3, kPairs = HostTierCpuWidths::kCount;
            double pair_ms[kPairs][kReps];
            cursor = 0;
            for (int rep = 0; rep < kReps; ++rep)
                for (int i = 0; i < kPairs; ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    run_one();
                    pair_ms[i][rep] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
            double sum = 0.0;
            for (auto & ms : pair_ms) {
                std::sort(ms, ms + kReps);
                sum += ms[kReps / 2];
            }
            return sum / double(kPairs * kCalNe);
        }
        double samples[9];
        for (int it = 0; it < 9; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            run_one();
            samples[it] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
                          double(kCalNe);
        }
        std::sort(samples, samples + 9);
        return samples[4];  // median cold-RAM run (matches steady-state decode/prefill DRAM latency)
    };

    const double t1 = std::clamp(measure_m(1), 0.005, 50.0);
    const double t_hi = std::clamp(measure_m(m_hi), t1, 200.0);

    out.vec_width = vec_w;
    if (vec_w == 1) {
        out.pass_ms = 0.0;
        out.tok_ms = t1;
    } else {
        const double slope = (m_hi > 1) ? std::max(0.005, (t_hi - t1) / double(m_hi - 1)) : 0.01;
        out.tok_ms = std::min(slope, t1 * 0.65);
        out.pass_ms = std::max(0.005, t1 - out.tok_ms);
    }
    return out;
}

double HostTierCpuExec::measure_ddr_gbps() {
    if (async_active_) throw std::logic_error("HostTierCpuExec: measure_ddr_gbps while async job is active");
    const ScopedCallerPin pin(this);
    constexpr size_t kBytes = size_t(96) << 20;  // 96 MiB > 32/64 MiB L3 caches
    const size_t n_u64 = kBytes / sizeof(uint64_t);
    std::vector<uint64_t> buf(n_u64);
    for (size_t i = 0; i < n_u64; i += 512) buf[i] = 1u;  // fault physical pages once
    const int n_chunks = std::max(1, threads_ * 4);
    std::vector<uint64_t> sums(size_t(n_chunks), 0);

    auto sweep = [&] {
        dispatch_stage(n_chunks, [&](int c) {
            const size_t lo = (n_u64 * size_t(c)) / size_t(n_chunks);
            const size_t hi = (n_u64 * size_t(c + 1)) / size_t(n_chunks);
            const uint64_t * p = buf.data();
            uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            size_t i = lo;
            for (; i + 3 < hi; i += 4) {
                s0 += p[i];
                s1 += p[i + 1];
                s2 += p[i + 2];
                s3 += p[i + 3];
            }
            for (; i < hi; ++i) s0 += p[i];
            sums[size_t(c)] = s0 + s1 + s2 + s3;
        });
    };
    sweep();  // warmup
    double best_gbps = 0.0;
    volatile uint64_t sink = 0;
    for (int r = 0; r < 3; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        sweep();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (uint64_t v : sums) sink = sink + v;
        if (ms > 0.05) best_gbps = std::max(best_gbps, double(kBytes) / (ms * 1.0e6));
    }
    park();
    return std::clamp(best_gbps > 0.0 ? best_gbps : 32.0, 4.0, 2000.0);
}

void HostTierCpuExec::start_async_f16(const HostTierCpuLayerDesc & desc, const uint16_t * x_f16, int n_tokens,
                                      std::vector<HostTierCpuAssignment> asgs, uint16_t * out_bf16, int max_threads) {
    if (async_active_) throw std::logic_error("HostTierCpuExec: start_async_f16 while previous async job is active");
    if (asgs.empty()) return;
    if (!async_thread_.joinable()) {
        const int pin_cpu = caller_pin_cpu();
        async_thread_ = std::thread([this, pin_cpu] {
            pin_this_thread(pin_cpu);
            for (;;) {
                AsyncJob job;
                {
                    std::unique_lock<std::mutex> lk(async_mu_);
                    async_cv_.wait(lk, [&] { return async_stop_ || async_has_job_; });
                    if (async_stop_) return;
                    job = std::move(async_job_);
                    async_has_job_ = false;
                }
                std::exception_ptr err;
                const auto t0 = std::chrono::steady_clock::now();
                {
                    // Reset active_threads_cap_ BEFORE publishing async_done_ so a caller that returns from
                    // wait_async() and immediately invokes synchronous run() never races on active_threads_cap_.
                    struct CapGuard {
                        int & ref;
                        ~CapGuard() noexcept { ref = 0; }
                    } cap_guard{active_threads_cap_};
                    active_threads_cap_ = job.max_threads > 0 ? std::clamp(job.max_threads, 1, threads_) : 0;
                    try {
                        if (!job.x_f16 || job.n_tokens <= 0)
                            throw std::invalid_argument("HostTierCpuExec: null input in start_async_f16");
                        std::vector<int> tok_remap(size_t(job.n_tokens), -1);
                        std::vector<uint8_t> seen_row(job.asgs.size(), 0u);
                        bool sparse_out = false;
                        std::vector<int> used_toks;
                        used_toks.reserve(std::min<size_t>(size_t(job.n_tokens), job.asgs.size()));
                        for (auto & a : job.asgs) {
                            if (a.token < 0 || a.token >= job.n_tokens || a.out_row < 0)
                                throw std::invalid_argument("HostTierCpuExec: invalid assignment in start_async_f16");
                            if (size_t(a.out_row) < seen_row.size()) {
                                if (seen_row[size_t(a.out_row)])
                                    throw std::invalid_argument("HostTierCpuExec: duplicate out_row in start_async_f16");
                                seen_row[size_t(a.out_row)] = 1u;
                            } else {
                                sparse_out = true;
                            }
                            int mapped = tok_remap[size_t(a.token)];
                            if (mapped < 0) {
                                mapped = int(used_toks.size());
                                tok_remap[size_t(a.token)] = mapped;
                                used_toks.push_back(a.token);
                            }
                            a.token = mapped;
                        }
                        if (sparse_out) {
                            std::vector<int> rows;
                            rows.reserve(job.asgs.size());
                            for (const auto & a : job.asgs) rows.push_back(a.out_row);
                            std::sort(rows.begin(), rows.end());
                            if (std::adjacent_find(rows.begin(), rows.end()) != rows.end())
                                throw std::invalid_argument("HostTierCpuExec: duplicate out_row in start_async_f16");
                        }
                        // Compact active rows into [0..n_used) so async_x_f32_ and format-specific per-token
                        // quantization caches (e.g. kq_x_) stay bounded by <= job.asgs.size() even on W = 32K.
                        const int n_used = int(used_toks.size());
                        const size_t need = size_t(n_used) * size_t(H_);
                        if (async_x_f32_.size() < need) async_x_f32_.resize(need);
                        const int rows_per_item = std::max(1, (n_used + threads_ * 4 - 1) / (threads_ * 4));
                        const int n_items = (n_used + rows_per_item - 1) / rows_per_item;
                        dispatch_stage(n_items, [&](int item) {
                            const int b0 = item * rows_per_item;
                            const int b1 = std::min(n_used, b0 + rows_per_item);
                            for (int bi = b0; bi < b1; ++bi) {
                                const size_t src_t = size_t(used_toks[size_t(bi)]);
                                f16_to_f32(job.x_f16 + src_t * size_t(H_), async_x_f32_.data() + size_t(bi) * size_t(H_), size_t(H_));
                            }
                        });
                        const float * x_ptr = async_x_f32_.data();
                        // Uniform X3 K-slice and FITQ 2.0 layers execute per-expert in L2-hot TLS scratch
                        // without allocating gu_/act_, so keep distinct experts in a single wave to avoid
                        // intermediate 512-assignment barriers.
                        const int job_f = resolve_layer_ff(job.desc, F_);
                        const bool single_wave =
                            job_f > 0 &&
                            (is_uniform_x3_kslice_layer(job.desc, H_, job_f) ||
                             (job.desc.up_type == GGML_FITQ2_EXPS && job.desc.down_type == GGML_FITQ2_EXPS));
                        const int wave_cap = (job.asgs.size() > size_t(kMaxAssign) && single_wave)
                                                 ? 0
                                                 : kMaxAssign;
                        std::stable_sort(job.asgs.begin(), job.asgs.end(),
                                         [](const HostTierCpuAssignment & a, const HostTierCpuAssignment & b) {
                                             return a.expert_id < b.expert_id;
                                         });
                        const auto waves = host_tier_plan_async_waves(job.asgs.data(), job.asgs.size(), wave_cap, kMaxTokens);
                        for (const auto & [w0, w1] : waves) {
                            run_impl(job.desc, x_ptr, n_used, job.asgs.data() + w0, int(w1 - w0), job.out_bf16);
                        }
                    } catch (...) {
                        err = std::current_exception();
                    }
                }
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                {
                    std::lock_guard<std::mutex> lk(async_mu_);
                    async_err_ = err;
                    async_last_ms_ = ms;
                    async_done_ = true;
                }
                async_cv_.notify_all();
            }
        });
    }
    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_job_ = {desc, x_f16, n_tokens, std::move(asgs), out_bf16, max_threads};
        async_err_ = nullptr;
        async_last_ms_ = 0.0;
        async_done_ = false;
        async_has_job_ = true;
        async_active_ = true;
    }
    async_cv_.notify_one();
}

double HostTierCpuExec::wait_async() {
    if (!async_active_) return 0.0;
    std::exception_ptr err;
    double ms = 0.0;
    {
        std::unique_lock<std::mutex> lk(async_mu_);
        async_cv_.wait(lk, [&] { return async_done_; });
        err = async_err_;
        async_err_ = nullptr;
        ms = async_last_ms_;
        async_active_ = false;
    }
    if (err) std::rethrow_exception(err);
    return ms;
}

void HostTierCpuExec::dispatch_stage(int n_items, const std::function<void(int)> & fn) {
    if (n_items <= 0) return;
    const int n_bg = int(workers_.size());
    const int cap_bg = (active_threads_cap_ > 0)
                           ? std::min(n_bg, std::max(0, active_threads_cap_ - 1))
                           : n_bg;
    for (int w = cap_bg; w < n_bg; ++w) {
        wsync_[size_t(w)]->park.store(true, std::memory_order_release);
    }
    const int active_bg = std::min(cap_bg, std::max(0, n_items - 1));
    if (active_bg == 0) {
        for (int i = 0; i < n_items; ++i) fn(i);
        return;
    }
    stage_items_ = n_items;
    stage_fn_ = &fn;
    stage_err_ = nullptr;
    next_item_.store(0, std::memory_order_relaxed);
    workers_done_.store(0, std::memory_order_relaxed);
    park_requested_.store(false, std::memory_order_relaxed);
    const uint64_t next_gen = ++dispatch_seq_;
    for (int w = 0; w < active_bg; ++w) {
        WorkerSync & ws = *wsync_[size_t(w)];
        ws.park.store(false, std::memory_order_relaxed);
        ws.gen.store(next_gen, std::memory_order_seq_cst);
        if (ws.sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(ws.mu);
            ws.cv.notify_one();
        }
    }
    // Calling thread participates as worker 0.
    std::exception_ptr main_err;
    for (int item; (item = next_item_.fetch_add(1, std::memory_order_relaxed)) < n_items;) {
        try {
            fn(item);
        } catch (...) {
            if (!main_err) main_err = std::current_exception();
        }
    }
    while (workers_done_.load(std::memory_order_acquire) < active_bg) TQ_CPU_PAUSE();
    stage_fn_ = nullptr;
    if (main_err) std::rethrow_exception(main_err);
    if (stage_err_) std::rethrow_exception(stage_err_);
}

void HostTierCpuExec::run(const HostTierCpuLayerDesc & desc, const float * x_f32, int n_tokens,
                          const HostTierCpuAssignment * asgs, int n_asg, uint16_t * out_bf16) {
    if (async_active_) throw std::logic_error("HostTierCpuExec: run while async job is active");
    if (n_asg <= 0) return;
    if (n_asg > kMaxAssign) throw std::invalid_argument("HostTierCpuExec: invalid run arguments");
    bool need_pin = false;
#if defined(__linux__)
    if (!pin_cpus_.empty()) {
        const int cur = sched_getcpu();
        if (cur < 0 || size_t(cur) >= worker_core_cpu_.size() || worker_core_cpu_[size_t(cur)] != 0u)
            need_pin = true;
    }
#endif
    const ScopedCallerPin pin(need_pin ? this : nullptr);
    run_impl(desc, x_f32, n_tokens, asgs, n_asg, out_bf16);
}

void HostTierCpuExec::run_impl(const HostTierCpuLayerDesc & desc, const float * x_f32, int n_tokens,
                               const HostTierCpuAssignment * asgs, int n_asg, uint16_t * out_bf16) {
    if (n_asg <= 0) return;
    if (!x_f32 || !asgs || !out_bf16 || n_tokens <= 0)
        throw std::invalid_argument("HostTierCpuExec: invalid run arguments");

    const int F = resolve_layer_ff(desc, F_);
    if (F <= 0)
        throw std::invalid_argument("HostTierCpuExec: invalid layer ff");
    ResolvedProj rg, ru, rd;
    if (!resolve_layer(desc, H_, F, rg, ru, rd))
        throw std::invalid_argument("HostTierCpuExec: unsupported layer projection format");

    const size_t off_g_w = 0;
    const size_t off_g_a = desc.piece[0];
    const size_t off_u_w = off_g_a + desc.piece[1];
    const size_t off_u_a = off_u_w + desc.piece[2];
    const size_t off_d_w = off_u_a + desc.piece[3];
    const size_t off_d_a = off_d_w + desc.piece[4];

    // Deduplicate assignments by distinct expert_id so each expert's weights are read ONCE from RAM.
    struct Group {
        int expert_id = -1;
        const char * block = nullptr;
        int nt = 0;
        int off = 0;
        int tok[kMaxTokens] = {};
        int out_row[kMaxTokens] = {};
        cpu::X3BodyView x3_g, x3_u, x3_d;
    };
    std::vector<Group> groups;
    groups.reserve(std::min<size_t>(size_t(n_asg), size_t(kMaxAssign)));
    const bool track_tok_used = rg.uses_q8 || ru.uses_q8;
    std::vector<uint8_t> tok_used(track_tok_used ? size_t(n_tokens) : 0u, 0u);
    int max_eid = -1;
    for (int i = 0; i < n_asg; ++i) {
        const auto & a = asgs[i];
        if (!a.block || a.expert_id < 0 || a.token < 0 || a.token >= n_tokens || a.out_row < 0)
            throw std::invalid_argument("HostTierCpuExec: invalid assignment");
        if (track_tok_used) tok_used[size_t(a.token)] = 1u;
        int g = int(groups.size());
        if (!groups.empty() && groups.back().expert_id == a.expert_id) {
            g = int(groups.size()) - 1;
        } else if (a.expert_id <= max_eid) {
            g = int(groups.size()) - 1;
            while (g >= 0 && groups[size_t(g)].expert_id != a.expert_id) --g;
            if (g < 0) g = int(groups.size());
        }
        if (g == int(groups.size())) {
            groups.push_back(Group{});
            groups.back().expert_id = a.expert_id;
            groups.back().block = a.block;
            if (a.expert_id > max_eid) max_eid = a.expert_id;
        } else if (groups[size_t(g)].block != a.block) {
            throw std::invalid_argument("HostTierCpuExec: mismatched block pointer for duplicate expert_id");
        }
        auto & grp = groups[size_t(g)];
        if (grp.nt >= kMaxTokens)
            throw std::invalid_argument("HostTierCpuExec: too many tokens sharing one expert");
        grp.tok[grp.nt] = a.token;
        grp.out_row[grp.nt] = a.out_row;
        ++grp.nt;
    }

    const int ne = int(groups.size());
    // LPT scheduling: process highest-token-count experts first when batches are heterogeneous so heavy
    // multi-token experts never become stragglers at the tail of a stage barrier.
    if (ne > 1) {
        bool hetero_all = false;
        for (int g = 1; g < ne; ++g)
            if (groups[size_t(g)].nt != groups[0].nt) { hetero_all = true; break; }
        if (hetero_all) {
            std::stable_sort(groups.begin(), groups.end(),
                             [](const Group & a, const Group & b) { return a.nt > b.nt; });
        }
    }
    int total_flat = 0;
    for (int g = 0; g < ne; ++g) {
        auto & grp = groups[size_t(g)];
        grp.off = total_flat;
        total_flat += grp.nt;
        if (rg.kind == ProjKind::X3 && !cpu::x3_body_parse(grp.block + off_g_w, desc.piece[0], F, H_, grp.x3_g))
            throw std::runtime_error("HostTierCpuExec: invalid X3 gate block");
        if (ru.kind == ProjKind::X3 && !cpu::x3_body_parse(grp.block + off_u_w, desc.piece[2], F, H_, grp.x3_u))
            throw std::runtime_error("HostTierCpuExec: invalid X3 up block");
        if (rd.kind == ProjKind::X3 && !cpu::x3_body_parse(grp.block + off_d_w, desc.piece[4], H_, F, grp.x3_d))
            throw std::runtime_error("HostTierCpuExec: invalid X3 down block");
    }

    using SClock = std::chrono::steady_clock;
    auto sms = [](SClock::time_point a, SClock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const bool do_prof = (stage_prof_ != nullptr);

    // Fast FITQ 2.0 (Block-128 A8 + FWHT-128 + F32 s_row) execution path (see cpu_fitq2.cpp).
    if (ne > 0 && ru.kind == ProjKind::Fitq2 && rd.kind == ProjKind::Fitq2) {
        const bool has_g = (rg.kind == ProjKind::Fitq2);
        const int eff_threads = (active_threads_cap_ > 0) ? std::min(threads_, active_threads_cap_) : threads_;
        std::vector<cpu::Fitq2ExpertGroup> f2_groups(static_cast<size_t>(ne));
        for (int g = 0; g < ne; ++g) {
            const auto & grp = groups[size_t(g)];
            f2_groups[size_t(g)] = {
                has_g ? (grp.block + off_g_w) : nullptr, has_g ? desc.piece[0] : 0u,
                grp.block + off_u_w, desc.piece[2], grp.block + off_d_w, desc.piece[4],
                grp.tok, grp.out_row, grp.nt, grp.off};
        }
        const cpu::Fitq2Act128Fn act_fn = has_g
            ? +[](const float * g128, const float * u128, float * d128, float p) { swiglu_range(g128, u128, d128, 128, p); }
            : +[](const float *, const float * u128, float * d128, float p) { clamped_relu_sqr_range(u128, d128, 128, p); };
        cpu::fitq2_exec_experts(
            f2_groups.data(), ne, total_flat, H_, F, has_g, eff_threads, x_f32,
            act_fn, has_g ? desc.swiglu_limit : desc.relu_clamp, f2bf_row, out_bf16, f2_scratch_,
            [this](int n, const std::function<void(int)> & fn) { dispatch_stage(n, fn); },
            do_prof ? &stage_prof_->s1_up_ms : nullptr, do_prof ? &stage_prof_->s3_dn_ms : nullptr);
        return;
    }

    // Fast contiguous K-sliced streaming path when all active projections use vectorized K-slice widths (KH in {4,5,6}):
    // walks trellis[kt][0..tiles_n-1] linearly in memory (100% hardware stream prefetcher hit rate,
    // zero cache-line waste), fuses input packing into Stage 1, and fuses SwiGLU / ClampedReluSqr + down packing
    // per 128-row band. Other X3 widths (e.g. KH=3,7,8,9 -> 1.5,3.5,4.0,4.5 bpw) fall back to x3_matmul_block.
    // Padded slots mix widths in one batch: the experts whose every projection has a K-slice width run as one batch, the
    // others as a second one.
    auto kslice_grp = [&](const Group & grp) {
        return kslice_kh_ok(grp.x3_u.kh) && kslice_kh_ok(grp.x3_d.kh) &&
               (rg.kind != ProjKind::X3 || kslice_kh_ok(grp.x3_g.kh));
    };
    const bool x3_ud = ne > 0 && ru.kind == ProjKind::X3 && rd.kind == ProjKind::X3;
    const int n_kslice = x3_ud ? int(std::count_if(groups.begin(), groups.end(), kslice_grp)) : 0;
    if (n_kslice > 0 && n_kslice < ne) {
        std::vector<HostTierCpuAssignment> part[2];
        for (const Group & grp : groups)
            for (int k = 0; k < grp.nt; ++k)
                part[kslice_grp(grp) ? 0 : 1].push_back({grp.tok[k], grp.out_row[k], grp.expert_id, grp.block});
        for (const auto & p : part) run_impl(desc, x_f32, n_tokens, p.data(), int(p.size()), out_bf16);
        return;
    }
    const bool x3_ud_kslice = n_kslice > 0;
    const bool kslice_swiglu = x3_ud_kslice && desc.activation == HostTierMoeAct::SwiGLU && rg.kind == ProjKind::X3;
    const bool kslice_relu_sqr = x3_ud_kslice && desc.activation == HostTierMoeAct::ClampedReluSqr &&
                                 rg.kind == ProjKind::None;
    if (kslice_swiglu || kslice_relu_sqr) {
        // Choose K-slice step dynamically per batch to balance work across `threads_` without tail waste.
        // Gate/up slices must be multiples of 8 tile-rows (128 inputs = 1 H128 block); down reads already-packed xh.
        const bool has_gate_k = kslice_swiglu;
        const int n_gu = has_gate_k ? 2 : 1;
        const int tiles_k_gu = H_ / 16;
        const int tiles_k_dn = F / 16;
        const int f_blks = F / 128;
        const int h_blks = H_ / 128;
        const float limit = desc.swiglu_limit;
        const float rclamp = desc.relu_clamp;

        // Partition `groups` (already sorted descending by `nt`) into:
        //   - `fused_idx`: exact `eff_threads`-aligned uniform-`nt` waves, or all experts when `eff_threads == 1`,
        //     `ne >= 4 * eff_threads`, or predicted LPT makespan stays within 12% of average (0 barriers).
        //   - `par_idx`: leftover tail / small heterogeneous experts, parallelized across all `eff_threads` cores.
        constexpr int kSubM = 6;
        const int eff_threads = (active_threads_cap_ > 0) ? std::min(threads_, active_threads_cap_) : threads_;
        std::vector<int> fused_idx, par_idx;
        fused_idx.reserve(size_t(ne));
        par_idx.reserve(size_t(ne));
        bool use_all_fused = (eff_threads <= 1 || ne >= 4 * eff_threads);
        if (!use_all_fused && ne >= eff_threads) {
            int nts_desc[4 * kMaxPoolThreads];
            for (int i = 0; i < ne; ++i) nts_desc[i] = groups[size_t(i)].nt;
            use_all_fused = host_tier_x3_lpt_fused_ok(nts_desc, ne, eff_threads);
        }
        if (use_all_fused) {
            for (int i = 0; i < ne; ++i) fused_idx.push_back(i);
        } else if (ne >= eff_threads) {
            int i = 0;
            while (i < ne) {
                int j = i + 1;
                while (j < ne && groups[size_t(j)].nt == groups[size_t(i)].nt) ++j;
                const int run_n = j - i;
                const int take = (run_n / eff_threads) * eff_threads;
                for (int k = 0; k < take; ++k) fused_idx.push_back(i + k);
                for (int k = take; k < run_n; ++k) par_idx.push_back(i + k);
                i = j;
            }
        } else {
            for (int i = 0; i < ne; ++i) par_idx.push_back(i);
        }

        // Shared Stage 1+2 executor for an N-band [b_lo, b_hi) of one expert (single per-worker TLS scratch).
        auto run_x3_gu_band = [&](const Group & grp, int b_lo, int b_hi,
                                  auto && pack_dst_fn, auto && record_xsum_fn) {
            const int nt = grp.nt;
            const int chunk_rows = (b_hi - b_lo) * 128;
            const int nt_lo = b_lo * 8;
            const int nt_hi = b_hi * 8;
            thread_local std::vector<float> tl_g, tl_u;
            const size_t need = size_t(nt) * size_t(chunk_rows);
            if (has_gate_k && tl_g.size() < need) tl_g.resize(need);
            if (tl_u.size() < need) tl_u.resize(need);

            alignas(32) float xh_loc[kSubM][512];  // up to 32 * 16 = 512 floats (4 H128 blocks)
            alignas(32) float gv128[128], uv128[128], act128[128];
            float gsum[kMaxTokens] = {}, usum[kMaxTokens] = {};
            const float * xp[kSubM];
            float * yp[kSubM];
            const int gu_step = (nt <= kSubM) ? 32 : 8;
            auto run_proj = [&](const cpu::X3BodyView & wv, float * dst_base, float * sum_arr) {
                for (int sub0 = 0; sub0 < tiles_k_gu; sub0 += gu_step) {
                    const int sub1 = std::min(tiles_k_gu, sub0 + gu_step);
                    const int nb = (sub1 - sub0) / 8;
                    for (int k0 = 0; k0 < nt; k0 += kSubM) {
                        const int m = std::min(kSubM, nt - k0);
                        for (int k = 0; k < m; ++k) {
                            const float * xr = x_f32 + size_t(grp.tok[k0 + k]) * size_t(H_);
                            for (int b = 0; b < nb; ++b) {
                                const int col0 = (sub0 + b * 8) * 16;
                                sum_arr[k0 + k] +=
                                    cpu::x3_pack_block128(xr + col0, wv.suh + col0, xh_loc[k] + b * 128);
                            }
                            xp[k] = xh_loc[k];
                            yp[k] = dst_base + size_t(k0 + k) * size_t(chunk_rows);
                        }
                        cpu::x3_matmul_kslice(wv, xp, m, sub0, sub1, yp, /*accumulate=*/sub0 > 0, nt_lo, nt_hi);
                    }
                }
            };
            if (has_gate_k) run_proj(grp.x3_g, tl_g.data(), gsum);
            run_proj(grp.x3_u, tl_u.data(), usum);
            for (int k = 0; k < nt; ++k) {
                const float * gp1 = has_gate_k ? (tl_g.data() + size_t(k) * size_t(chunk_rows)) : nullptr;
                const float * up1 = tl_u.data() + size_t(k) * size_t(chunk_rows);
                for (int b = b_lo; b < b_hi; ++b) {
                    const int lb = b - b_lo;
                    if (has_gate_k) {
                        cpu::x3_finalize_band(grp.x3_g, b, &gp1, 1, gsum[k], gv128, lb);
                        cpu::x3_finalize_band(grp.x3_u, b, &up1, 1, usum[k], uv128, lb);
                        swiglu_range(gv128, uv128, act128, 128, limit);
                    } else {
                        cpu::x3_finalize_band(grp.x3_u, b, &up1, 1, usum[k], uv128, lb);
                        clamped_relu_sqr_range(uv128, act128, 128, rclamp);
                    }
                    const float xs = cpu::x3_pack_block128(act128, grp.x3_d.suh + size_t(b) * 128u, pack_dst_fn(k, b));
                    record_xsum_fn(k, b, xs);
                }
            }
        };

        if (!fused_idx.empty()) {
            const auto t_s1 = do_prof ? SClock::now() : SClock::time_point{};
            dispatch_stage(int(fused_idx.size()), [&](int item) {
                const auto & grp = groups[size_t(fused_idx[size_t(item)])];
                thread_local std::vector<float> tl_dn_pack, tl_dn;
                const int nt = grp.nt;
                const size_t need_gu = size_t(nt) * size_t(F);
                const size_t need_dn = size_t(nt) * size_t(H_);
                if (tl_dn_pack.size() < need_gu) tl_dn_pack.resize(need_gu);
                if (tl_dn.size() < need_dn) tl_dn.resize(need_dn);

                float dsum[kMaxTokens] = {};
                run_x3_gu_band(
                    grp, 0, f_blks,
                    [&](int k, int b) { return tl_dn_pack.data() + size_t(k) * size_t(F) + size_t(b) * 128u; },
                    [&](int k, int, float xs) { dsum[k] += xs; });

                alignas(32) float y128[128];
                const float * xp[kSubM];
                float * yp[kSubM];
                const int dn_step = (nt <= kSubM) ? tiles_k_dn : 32;
                for (int sub0 = 0; sub0 < tiles_k_dn; sub0 += dn_step) {
                    const int sub1 = std::min(tiles_k_dn, sub0 + dn_step);
                    for (int k0 = 0; k0 < nt; k0 += kSubM) {
                        const int m = std::min(kSubM, nt - k0);
                        for (int k = 0; k < m; ++k) {
                            xp[k] = tl_dn_pack.data() + size_t(k0 + k) * size_t(F) + size_t(sub0) * 16u;
                            yp[k] = tl_dn.data() + size_t(k0 + k) * size_t(H_);
                        }
                        cpu::x3_matmul_kslice(grp.x3_d, xp, m, sub0, sub1, yp, /*accumulate=*/sub0 > 0);
                    }
                }
                for (int k = 0; k < nt; ++k) {
                    const float * dp1 = tl_dn.data() + size_t(k) * size_t(H_);
                    uint16_t * dst_row = out_bf16 + size_t(grp.out_row[k]) * size_t(H_);
                    for (int b = 0; b < h_blks; ++b) {
                        cpu::x3_finalize_band(grp.x3_d, b, &dp1, 1, dsum[k], y128);
                        f2bf_row(y128, dst_row + size_t(b) * 128u, 128);
                    }
                }
            });
            if (do_prof) stage_prof_->s1_up_ms += sms(t_s1, SClock::now());
        }
        if (par_idx.empty()) return;

        // Bound scratch memory to <= 128 flat assignments per wave while keeping every distinct expert
        // intact so its weights are read from RAM exactly once across all n_tokens <= 64.
        constexpr int kKsliceBatchFlat = 128;
        const int par_ne = int(par_idx.size());
        std::vector<int> loc_offs(size_t(par_ne), 0);
        for (int p_begin = 0; p_begin < par_ne;) {
            int p_end = p_begin;
            int batch_flat = 0;
            int min_nt = kMaxTokens + 1, max_nt = 0;
            while (p_end < par_ne &&
                   (batch_flat == 0 || batch_flat + groups[size_t(par_idx[size_t(p_end)])].nt <= kKsliceBatchFlat)) {
                loc_offs[size_t(p_end)] = batch_flat;
                const int nt = groups[size_t(par_idx[size_t(p_end)])].nt;
                batch_flat += nt;
                min_nt = std::min(min_nt, nt);
                max_nt = std::max(max_nt, nt);
                ++p_end;
            }
            const int b_ne = p_end - p_begin;
            const bool hetero = (b_ne > 1 && max_nt > min_nt);

            const int min_items = (hetero || (b_ne >= eff_threads && b_ne < 2 * eff_threads))
                                      ? (2 * eff_threads)
                                      : eff_threads;
            const int n_s_dn = host_tier_x3_kslice_count(tiles_k_dn, 4, b_ne, eff_threads, min_items, kMaxKslice);
            const int kt_dn_step = tiles_k_dn / n_s_dn;

            // For tall/narrow 3-matrix SwiGLU projections (H >= F, e.g. 5120x2304), K-slice already exposes
            // 2 * b_ne full-width contiguous gate/up streams with 1x H128 input packing and avoids N-band's
            // strided row skips and redundant per-band input packing. Keep N-band for wide projections
            // (H < F, e.g. 2-matrix 1536x7168) where F dominates and K-slice reduction traffic is large.
            const int n_chunks = (has_gate_k && H_ >= F)
                                     ? 0
                                     : host_tier_x3_nband_chunks(f_blks, b_ne, eff_threads, hetero);

            const size_t dn_pack_need = size_t(batch_flat) * size_t(F);  // H128(act * suh) [batch_flat][F]
            const size_t xsum_dn_need = size_t(batch_flat) * size_t(f_blks);
            const size_t acc_dn_need = size_t(batch_flat) * size_t(n_s_dn) * size_t(H_);
            if (x3_down_pack_.size() < dn_pack_need) x3_down_pack_.resize(dn_pack_need);
            if (x3_xsum_dn_.size() < xsum_dn_need) x3_xsum_dn_.resize(xsum_dn_need);
            if (x3_acc_dn_.size() < acc_dn_need) x3_acc_dn_.resize(acc_dn_need);

            auto acc_dn_ptr = [&](int idx, int s) -> float * {
                return x3_acc_dn_.data() + (size_t(idx) * size_t(n_s_dn) + size_t(s)) * size_t(H_);
            };

            const auto t_s1 = do_prof ? SClock::now() : SClock::time_point{};
            if (n_chunks > 0) {
                // Fused Stage 1+2 over disjoint N-band chunks (ceil chunks first for LPT tail balance):
                // zero K-slice reduction buffer, zero Stage 2 barrier.
                const int q_blks = f_blks / n_chunks;
                const int rem_blks = f_blks % n_chunks;
                dispatch_stage(b_ne * n_chunks, [&](int item) {
                    const int pi = p_begin + item / n_chunks;
                    const int ci = item % n_chunks;
                    const auto & grp = groups[size_t(par_idx[size_t(pi)])];
                    const int loc_off = loc_offs[size_t(pi)];
                    const int b_lo = ci * q_blks + std::min(ci, rem_blks);
                    const int b_hi = b_lo + q_blks + (ci < rem_blks ? 1 : 0);
                    run_x3_gu_band(
                        grp, b_lo, b_hi,
                        [&](int k, int b) {
                            return x3_down_pack_.data() + size_t(loc_off + k) * size_t(F) + size_t(b) * 128u;
                        },
                        [&](int k, int b, float xs) {
                            x3_xsum_dn_[size_t(loc_off + k) * size_t(f_blks) + size_t(b)] = xs;
                        });
                });
                if (do_prof) stage_prof_->s1_up_ms += sms(t_s1, SClock::now());
            } else {
                const int n_s_gu = host_tier_x3_kslice_count(h_blks, 1, b_ne * n_gu, eff_threads, min_items, kMaxKslice);
                const int kt_gu_step = tiles_k_gu / n_s_gu;
                const size_t acc_gu_need = size_t(batch_flat) * size_t(n_gu) * size_t(n_s_gu) * size_t(F);
                const size_t xsum_gu_need = size_t(batch_flat) * size_t(n_gu) * size_t(n_s_gu);
                if (x3_acc_gu_.size() < acc_gu_need) x3_acc_gu_.resize(acc_gu_need);
                if (x3_xsum_gu_.size() < xsum_gu_need) x3_xsum_gu_.resize(xsum_gu_need);
                auto acc_gu_ptr = [&](int idx, int slot_p, int s) -> float * {
                    return x3_acc_gu_.data() + ((size_t(idx) * size_t(n_gu) + size_t(slot_p)) * size_t(n_s_gu) + size_t(s)) * size_t(F);
                };
                auto xsum_gu_ref = [&](int idx, int slot_p, int s) -> float & {
                    return x3_xsum_gu_[(size_t(idx) * size_t(n_gu) + size_t(slot_p)) * size_t(n_s_gu) + size_t(s)];
                };
                // Stage 1: pack slice inputs on stack + contiguous K-slice streaming for gate (optional) and up.
                const int gu_per = n_gu * n_s_gu;
                dispatch_stage(b_ne * gu_per, [&](int item) {
                    const int pi = p_begin + item / gu_per;
                    const int rem = item % gu_per;
                    const int slot_p = has_gate_k ? (rem / n_s_gu) : 0;
                    const bool is_up = !has_gate_k || (slot_p != 0);
                    const int s = rem % n_s_gu;
                    const auto & grp = groups[size_t(par_idx[size_t(pi)])];
                    const int loc_off = loc_offs[size_t(pi)];
                    const auto & wv = is_up ? grp.x3_u : grp.x3_g;
                    const int kt0 = s * kt_gu_step;
                    const int kt1 = kt0 + kt_gu_step;
                    alignas(32) float xh_loc[kMaxTokens][512];  // up to 32 * 16 = 512 floats/token
                    const float * xp_ptrs[kMaxTokens];
                    float * ap_ptrs[kMaxTokens];
                    float ssum[kMaxTokens] = {};
                    for (int k = 0; k < grp.nt; ++k) {
                        xp_ptrs[k] = xh_loc[k];
                        ap_ptrs[k] = acc_gu_ptr(loc_off + k, slot_p, s);
                    }
                    for (int sub0 = kt0; sub0 < kt1; sub0 += 32) {
                        const int sub1 = std::min(kt1, sub0 + 32);
                        const int n_b128 = (sub1 - sub0) / 8;  // 1..4
                        for (int k = 0; k < grp.nt; ++k) {
                            const float * xr = x_f32 + size_t(grp.tok[k]) * size_t(H_);
                            for (int b = 0; b < n_b128; ++b) {
                                const int col0 = (sub0 + b * 8) * 16;
                                ssum[k] += cpu::x3_pack_block128(xr + col0, wv.suh + col0, xh_loc[k] + b * 128);
                            }
                        }
                        cpu::x3_matmul_kslice(wv, xp_ptrs, grp.nt, sub0, sub1, ap_ptrs, /*accumulate=*/sub0 > kt0);
                    }
                    for (int k = 0; k < grp.nt; ++k) xsum_gu_ref(loc_off + k, slot_p, s) = ssum[k];
                });
                const auto t_s2 = do_prof ? SClock::now() : SClock::time_point{};
                if (do_prof) stage_prof_->s1_up_ms += sms(t_s1, t_s2);

                // Stage 2: reduce K-slices per 128-row band, apply SwiGLU or ClampedReluSqr, and pack down input block.
                dispatch_stage(b_ne * f_blks, [&](int item) {
                    const int pi = p_begin + item / f_blks;
                    const int b = item % f_blks;
                    const auto & grp = groups[size_t(par_idx[size_t(pi)])];
                    const int loc_off = loc_offs[size_t(pi)];
                    const float * slices[kMaxKslice];
                    alignas(32) float gv128[128], uv128[128], act128[128];
                    auto finalize_gu = [&](int idx, int slot_p, const cpu::X3BodyView & wv, float * dst128) {
                        float xs = 0.0f;
                        for (int s = 0; s < n_s_gu; ++s) {
                            slices[s] = acc_gu_ptr(idx, slot_p, s);
                            xs += xsum_gu_ref(idx, slot_p, s);
                        }
                        cpu::x3_finalize_band(wv, b, slices, n_s_gu, xs, dst128);
                    };
                    for (int k = 0; k < grp.nt; ++k) {
                        const int idx = loc_off + k;
                        if (has_gate_k) {
                            finalize_gu(idx, 0, grp.x3_g, gv128);
                            finalize_gu(idx, 1, grp.x3_u, uv128);
                            swiglu_range(gv128, uv128, act128, 128, limit);
                        } else {
                            finalize_gu(idx, 0, grp.x3_u, uv128);
                            clamped_relu_sqr_range(uv128, act128, 128, rclamp);
                        }
                        float * dst_pack = x3_down_pack_.data() + size_t(idx) * size_t(F) + size_t(b) * 128u;
                        x3_xsum_dn_[size_t(idx) * size_t(f_blks) + size_t(b)] =
                            cpu::x3_pack_block128(act128, grp.x3_d.suh + size_t(b) * 128u, dst_pack);
                    }
                });
                if (do_prof) stage_prof_->s2_act_ms += sms(t_s2, SClock::now());
            }

            const auto t_s3 = do_prof ? SClock::now() : SClock::time_point{};
            // Stage 3: contiguous K-slice streaming for down projection.
            dispatch_stage(b_ne * n_s_dn, [&](int item) {
                const int pi = p_begin + item / n_s_dn;
                const int s = item % n_s_dn;
                const auto & grp = groups[size_t(par_idx[size_t(pi)])];
                const int loc_off = loc_offs[size_t(pi)];
                const int kt0 = s * kt_dn_step;
                const int kt1 = kt0 + kt_dn_step;
                const float * xp_ptrs[kMaxTokens];
                float * ap_ptrs[kMaxTokens];
                for (int k = 0; k < grp.nt; ++k) {
                    const int idx = loc_off + k;
                    xp_ptrs[k] = x3_down_pack_.data() + size_t(idx) * size_t(F) + size_t(kt0) * 16u;
                    ap_ptrs[k] = acc_dn_ptr(idx, s);
                }
                cpu::x3_matmul_kslice(grp.x3_d, xp_ptrs, grp.nt, kt0, kt1, ap_ptrs);
            });

            // Stage 4: reduce down K-slices per 128-row band and write BF16 rows directly to out_bf16.
            dispatch_stage(b_ne * h_blks, [&](int item) {
                const int pi = p_begin + item / h_blks;
                const int b = item % h_blks;
                const auto & grp = groups[size_t(par_idx[size_t(pi)])];
                const int loc_off = loc_offs[size_t(pi)];
                const float * d_slices[kMaxKslice];
                alignas(32) float y128[128];
                for (int k = 0; k < grp.nt; ++k) {
                    const int idx = loc_off + k;
                    float xsd = 0.0f;
                    for (int fb = 0; fb < f_blks; ++fb) xsd += x3_xsum_dn_[size_t(idx) * size_t(f_blks) + size_t(fb)];
                    for (int s = 0; s < n_s_dn; ++s) d_slices[s] = acc_dn_ptr(idx, s);
                    cpu::x3_finalize_band(grp.x3_d, b, d_slices, n_s_dn, xsd, y128);
                    uint16_t * dst = out_bf16 + size_t(grp.out_row[k]) * size_t(H_) + size_t(b) * 128u;
                    f2bf_row(y128, dst, 128);
                }
            });
            if (do_prof) stage_prof_->s3_dn_ms += sms(t_s3, SClock::now());
            p_begin = p_end;
        }
        return;
    }

    if (n_asg > kMaxAssign) throw std::invalid_argument("HostTierCpuExec: invalid run arguments");
    const bool has_gate = (rg.kind != ProjKind::None);
    const float limit = desc.swiglu_limit;
    const float rclamp = desc.relu_clamp;
    const bool relu_sqr = (desc.activation == HostTierMoeAct::ClampedReluSqr);
    // resolve_layer() already validates down_col_major (sparse MXFP4 + ClampedReluSqr) and gate-free ClampedReluSqr.
    const bool use_sparse_down = desc.down_col_major;
    const bool fuse_relu_s1 = relu_sqr && (ru.kind == ProjKind::KQuant || ru.kind == ProjKind::IqBank);
    const bool d_mxfp4 = (rd.kind == ProjKind::KQuant && rd.type == cpu::kMxfp4Split && (F & 63) == 0);
    // Fuse Stage 2 ClampedReluSqr + Q8 activation quantization directly into Stage 1 while activations stay hot in L1D,
    // avoiding gu_/act_ DRAM traffic and eliminating the Stage 2 barrier completely.
    const bool fuse_q8_s1 = fuse_relu_s1 && !use_sparse_down && rd.uses_q8 && !rd.needs_qk &&
                            rd.act_block > 0 && (F % rd.act_block) == 0;

    if (!fuse_relu_s1 && gu_.size() < size_t(total_flat) * 2u * size_t(F)) gu_.resize(size_t(total_flat) * 2u * size_t(F));
    if (!fuse_q8_s1 && act_.size() < size_t(total_flat) * size_t(F)) act_.resize(size_t(total_flat) * size_t(F));
    if (fuse_q8_s1) {
        if (int(kq_a_.size()) < total_flat) kq_a_.resize(size_t(total_flat));
        for (int idx = 0; idx < total_flat; ++idx)
            cpu::quantize_x_prepare(kq_a_[size_t(idx)], F, rd.act_block, d_mxfp4);
    }

    // Stage 0: pack / quantize inputs (Q8_K Xq for KQuant + Q8-capable IqBank; X3 pack for X3).
    if (rg.kind == ProjKind::X3) {
        if (int(x3_pg_.size()) < ne) x3_pg_.resize(size_t(ne));
    }
    if (ru.kind == ProjKind::X3) {
        if (int(x3_pu_.size()) < ne) x3_pu_.resize(size_t(ne));
    }
    if (rd.kind == ProjKind::X3) {
        if (int(x3_pd_.size()) < ne) x3_pd_.resize(size_t(ne));
    }
    const bool share_gu = rg.uses_q8 && ru.uses_q8 && (ru.act_block == rg.act_block);
    const bool g_mxfp4 = rg.kind == ProjKind::KQuant && rg.type == cpu::kMxfp4Split;
    const bool u_mxfp4 = ru.kind == ProjKind::KQuant && ru.type == cpu::kMxfp4Split;
    const int up_x_base = (ru.uses_q8 && !share_gu) ? n_tokens : 0;
    if (rg.uses_q8 || ru.uses_q8) {
        if (int(kq_x_.size()) < n_tokens * 2) kq_x_.resize(size_t(n_tokens) * 2u);
        for (int t = 0; t < n_tokens; ++t) {
            if (!tok_used[size_t(t)]) continue;
            if (rg.uses_q8)
                cpu::quantize_x(x_f32 + size_t(t) * size_t(H_), H_, kq_x_[size_t(t)], rg.act_block,
                                share_gu ? (rg.needs_qk || ru.needs_qk) : rg.needs_qk,
                                share_gu ? (g_mxfp4 || u_mxfp4) : g_mxfp4);
            if (ru.uses_q8 && !share_gu)
                cpu::quantize_x(x_f32 + size_t(t) * size_t(H_), H_, kq_x_[size_t(n_tokens + t)], ru.act_block,
                                ru.needs_qk, u_mxfp4);
        }
    }
    if (rg.kind == ProjKind::X3 || ru.kind == ProjKind::X3) {
        dispatch_stage(ne, [&](int g) {
            const auto & grp = groups[size_t(g)];
            const float * xp[kMaxTokens];
            for (int k = 0; k < grp.nt; ++k) xp[k] = x_f32 + size_t(grp.tok[k]) * size_t(H_);
            if (rg.kind == ProjKind::X3) cpu::x3_pack_inputs(xp, grp.nt, grp.x3_g.suh, H_, x3_pg_[size_t(g)]);
            if (ru.kind == ProjKind::X3) cpu::x3_pack_inputs(xp, grp.nt, grp.x3_u.suh, H_, x3_pu_[size_t(g)]);
        });
    }

    const auto t_s1 = do_prof ? SClock::now() : SClock::time_point{};
    // Stage 1: gate (optional) + up projections across all distinct experts (fusing ClampedReluSqr + Q8 in L1D when eligible).
    const int s1_rows = fuse_q8_s1 ? std::max(kKqRows1, rd.act_block) : kKqRows1;
    const int g_blks = !has_gate ? 0 : (rg.kind == ProjKind::X3 ? (F / 128) : ((F + s1_rows - 1) / s1_rows));
    const int u_blks = ru.kind == ProjKind::X3 ? (F / 128) : ((F + s1_rows - 1) / s1_rows);
    const int gu_per = g_blks + u_blks;
    dispatch_stage(ne * gu_per, [&](int item) {
        const int g = item / gu_per;
        const int slot = item % gu_per;
        const bool is_up = slot >= g_blks;
        const int blk = is_up ? (slot - g_blks) : slot;
        const auto & grp = groups[size_t(g)];
        const auto & rp = is_up ? ru : rg;
        const int half_off = is_up ? F : 0;
        if (rp.kind == ProjKind::X3) {
            float * yp[kMaxTokens];
            for (int k = 0; k < grp.nt; ++k)
                yp[k] = gu_.data() + size_t(grp.off + k) * 2u * size_t(F) + size_t(half_off + blk * 128);
            cpu::x3_matmul_block(is_up ? grp.x3_u : grp.x3_g, is_up ? x3_pu_[size_t(g)] : x3_pg_[size_t(g)], blk, yp);
        } else {
            const int r0 = blk * s1_rows;
            const int r1 = std::min(F, r0 + s1_rows);
            const auto * W = reinterpret_cast<const uint8_t *>(grp.block + (is_up ? off_u_w : off_g_w));
            const size_t aux_b = is_up ? desc.piece[3] : desc.piece[1];
            const auto * A = aux_b ? reinterpret_cast<const uint8_t *>(grp.block + (is_up ? off_u_a : off_g_a)) : nullptr;
            const int x_base = is_up ? up_x_base : 0;
            auto get_xq = [&](int k) { return &kq_x_[size_t(x_base + grp.tok[k])]; };
            auto get_xf = [&](int k) { return x_f32 + size_t(grp.tok[k]) * size_t(H_); };
            const int rc = r1 - r0;
            float * dst_base = nullptr;
            size_t dst_stride = 0;
            if (fuse_q8_s1) {
                thread_local std::vector<float> tl_act;
                const size_t need = size_t(grp.nt) * size_t(rc);
                if (tl_act.size() < need) tl_act.resize(need);
                dst_base = tl_act.data();
                dst_stride = size_t(rc);
            } else if (fuse_relu_s1) {
                dst_base = act_.data() + size_t(grp.off) * size_t(F) + size_t(r0);
                dst_stride = size_t(F);
            } else {
                dst_base = gu_.data() + size_t(grp.off) * 2u * size_t(F) + size_t(half_off + r0);
                dst_stride = 2u * size_t(F);
            }
            auto get_dst = [&](int k) { return dst_base + size_t(k) * dst_stride; };
            if (rp.kind == ProjKind::IqBank) run_iq_bank_rows(rp, W, A, H_, r0, r1, grp.nt, get_xq, get_xf, get_dst);
            else run_kq_rows(rp.type, W, A, H_, r0, r1, grp.nt, get_xq, get_dst);
            if (fuse_relu_s1) {
                for (int k = 0; k < grp.nt; ++k) {
                    float * dst = get_dst(k);
                    clamped_relu_sqr_range(dst, dst, rc, rclamp);
                    if (fuse_q8_s1) cpu::quantize_x_range(dst, r0, rc, kq_a_[size_t(grp.off + k)]);
                }
            }
        }
    });
    const auto t_s2 = do_prof ? SClock::now() : SClock::time_point{};
    if (do_prof) stage_prof_->s1_up_ms += sms(t_s1, t_s2);

    // Stage 2: SwiGLU (+ optional DS41 clamp) or ClampedReluSqr (NemoChonk) and down-projection input pack/quantize.
    if (use_sparse_down) {
        std::vector<int> sparse_off(size_t(ne), 0);
        struct SpBuildJob { int g, k0, m; };
        std::vector<SpBuildJob> sp_jobs;
        sp_jobs.reserve(size_t(total_flat));
        for (int g = 0; g < ne; ++g) {
            sparse_off[size_t(g)] = int(sp_jobs.size());
            const int nt = groups[size_t(g)].nt;
            for (int k0 = 0; k0 < nt; k0 += cpu::SparseMxfp4Act::kMaxN) {
                sp_jobs.push_back({g, k0, std::min(cpu::SparseMxfp4Act::kMaxN, nt - k0)});
            }
        }
        const int total_sparse = int(sp_jobs.size());
        if (int(sparse_dn_.size()) < total_sparse) sparse_dn_.resize(size_t(total_sparse));
        if (!fuse_relu_s1) {
            if (total_flat <= threads_ && F >= 512 && (F % 256) == 0) {
                const int s2_blks = F / 256;
                dispatch_stage(total_flat * s2_blks, [&](int item) {
                    const int idx = item / s2_blks;
                    const int j0 = (item % s2_blks) * 256;
                    const float * gu = gu_.data() + size_t(idx) * 2u * size_t(F);
                    float * dst = act_.data() + size_t(idx) * size_t(F) + size_t(j0);
                    clamped_relu_sqr_range(gu + F + j0, dst, 256, rclamp);
                });
            } else {
                dispatch_stage(ne, [&](int g) {
                    const auto & grp = groups[size_t(g)];
                    for (int k = 0; k < grp.nt; ++k) {
                        const int idx = grp.off + k;
                        const float * gu = gu_.data() + size_t(idx) * 2u * size_t(F);
                        float * dst = act_.data() + size_t(idx) * size_t(F);
                        clamped_relu_sqr_range(gu + F, dst, F, rclamp);
                    }
                });
            }
        }
        dispatch_stage(total_sparse, [&](int si) {
            const auto & jb = sp_jobs[size_t(si)];
            const auto & grp = groups[size_t(jb.g)];
            const float * ap[cpu::SparseMxfp4Act::kMaxN];
            for (int j = 0; j < jb.m; ++j) ap[j] = act_.data() + size_t(grp.off + jb.k0 + j) * size_t(F);
            cpu::build_sparse_mxfp4_act(jb.m, F, ap, sparse_dn_[size_t(si)]);
        });

        if (do_prof) {
            const auto t_s3 = SClock::now();
            stage_prof_->s2_act_ms += sms(t_s2, t_s3);
            for (int si = 0; si < total_sparse; ++si) {
                stage_prof_->sp_act_cols += uint64_t(sparse_dn_[size_t(si)].n_tot);
                stage_prof_->sp_tot_cols += uint64_t(F);
            }
        }
        const auto t_s3_0 = do_prof ? SClock::now() : SClock::time_point{};
        // Stage 3 (sparse column-major MXFP4 down): skip zero ClampedReluSqr columns completely.
        // Keep sp_row_blk = 256 whenever ne >= 3 so mxfp4_col_sparse_avx2_n1 hits its 128B adjacent-line NTA fast path.
        const int eff_th = (active_threads_cap_ > 0) ? std::min(threads_, active_threads_cap_) : threads_;
        int sp_row_blk = 256;
        if (eff_th > 1 && (ne <= 2 || (ne * ((H_ + 255) / 256)) < eff_th * 2)) {
            sp_row_blk = 128;
        }
        const int sp_blks = (H_ + sp_row_blk - 1) / sp_row_blk;
        dispatch_stage(ne * sp_blks, [&](int item) {
            const int g = item / sp_blks;
            const int blk = item % sp_blks;
            const auto & grp = groups[size_t(g)];
            const int r0 = blk * sp_row_blk;
            const int rc = std::min(sp_row_blk, H_ - r0);
            const auto * W = reinterpret_cast<const uint8_t *>(grp.block + off_d_w);
            const auto * A = reinterpret_cast<const uint8_t *>(grp.block + off_d_a);
            alignas(32) float ytmp[cpu::SparseMxfp4Act::kMaxN][256];
            for (int k0 = 0, ci = 0; k0 < grp.nt; k0 += cpu::SparseMxfp4Act::kMaxN, ++ci) {
                const int m = std::min(cpu::SparseMxfp4Act::kMaxN, grp.nt - k0);
                float * yp[cpu::SparseMxfp4Act::kMaxN];
                for (int j = 0; j < m; ++j) yp[j] = ytmp[j];
                cpu::mxfp4_col_sparse_matmul(W, A, H_, F, sparse_dn_[size_t(sparse_off[size_t(g)] + ci)],
                                             r0, r0 + rc, yp);
                for (int j = 0; j < m; ++j) {
                    uint16_t * dst = out_bf16 + size_t(grp.out_row[k0 + j]) * size_t(H_) + size_t(r0);
                    f2bf_row(ytmp[j], dst, rc);
                }
            }
        });
        if (do_prof) stage_prof_->s3_dn_ms += sms(t_s3_0, SClock::now());
        return;
    }

    if (!fuse_q8_s1 && (!fuse_relu_s1 || rd.uses_q8 || rd.kind == ProjKind::X3)) {
        if (rd.uses_q8 && int(kq_a_.size()) < total_flat) kq_a_.resize(size_t(total_flat));
        if (rd.kind != ProjKind::X3 && !rd.needs_qk && total_flat <= threads_ && F >= 512 && (F % 256) == 0) {
            const int s2_blks = F / 256;
            if (rd.uses_q8) {
                for (int idx = 0; idx < total_flat; ++idx)
                    cpu::quantize_x_prepare(kq_a_[size_t(idx)], F, rd.act_block, d_mxfp4);
            }
            dispatch_stage(total_flat * s2_blks, [&](int item) {
                const int idx = item / s2_blks;
                const int j0 = (item % s2_blks) * 256;
                float * dst = act_.data() + size_t(idx) * size_t(F) + size_t(j0);
                if (!fuse_relu_s1) {
                    const float * gu = gu_.data() + size_t(idx) * 2u * size_t(F);
                    if (relu_sqr) clamped_relu_sqr_range(gu + F + j0, dst, 256, rclamp);
                    else swiglu_range(gu + j0, gu + F + j0, dst, 256, limit);
                }
                if (rd.uses_q8) cpu::quantize_x_range(dst, j0, 256, kq_a_[size_t(idx)]);
            });
        } else {
            dispatch_stage(ne, [&](int g) {
                const auto & grp = groups[size_t(g)];
                const float * ap[kMaxTokens];
                for (int k = 0; k < grp.nt; ++k) {
                    const int idx = grp.off + k;
                    float * dst = act_.data() + size_t(idx) * size_t(F);
                    if (!fuse_relu_s1) {
                        const float * gu = gu_.data() + size_t(idx) * 2u * size_t(F);
                        if (relu_sqr) clamped_relu_sqr_range(gu + F, dst, F, rclamp);
                        else swiglu_range(gu, gu + F, dst, F, limit);
                    }
                    if (rd.uses_q8) cpu::quantize_x(dst, F, kq_a_[size_t(idx)], rd.act_block, rd.needs_qk, d_mxfp4);
                    ap[k] = dst;
                }
                if (rd.kind == ProjKind::X3) cpu::x3_pack_inputs(ap, grp.nt, grp.x3_d.suh, F, x3_pd_[size_t(g)]);
            });
        }
    }
    const auto t_ns3_0 = do_prof ? SClock::now() : SClock::time_point{};
    if (do_prof) stage_prof_->s2_act_ms += sms(t_s2, t_ns3_0);

    // Stage 3: down projection -> BF16 rows written directly to `out_bf16[out_row * H]`.
    const int eff_th = (active_threads_cap_ > 0) ? std::min(threads_, active_threads_cap_) : threads_;
    int dn_row_blk = kKqRows3;
    if (rd.kind != ProjKind::X3 && eff_th > 1) {
        const int base_blks = (H_ + kKqRows3 - 1) / kKqRows3;
        if (ne == 1 && rd.kind == ProjKind::IqBank && eff_th >= 16) {
            dn_row_blk = std::clamp(((H_ + eff_th - 1) / eff_th + 3) & ~3, 32, kKqRows3);
        } else if (ne * base_blks < eff_th * 2) {
            const int target = (H_ * ne + eff_th * 2 - 1) / (eff_th * 2);
            dn_row_blk = std::clamp((target + 15) & ~15, 32, kKqRows3);
        } else if ((ne * base_blks) % eff_th != 0 && (H_ % 64) == 0 && (ne * (H_ / 64)) % eff_th == 0) {
            dn_row_blk = 64;
        }
    }
    const int dn_blks = rd.kind == ProjKind::X3 ? (H_ / 128) : ((H_ + dn_row_blk - 1) / dn_row_blk);
    dispatch_stage(ne * dn_blks, [&](int item) {
        const int g = item / dn_blks;
        const int blk = item % dn_blks;
        const auto & grp = groups[size_t(g)];
        alignas(32) float ytmp[kMaxTokens][kKqRows3];
        const int step = rd.kind == ProjKind::X3 ? 128 : dn_row_blk;
        const int r0 = blk * step;
        const int rc = std::min(step, H_ - r0);
        if (rd.kind == ProjKind::X3) {
            float * yp[kMaxTokens];
            for (int k = 0; k < grp.nt; ++k) yp[k] = ytmp[k];
            cpu::x3_matmul_block(grp.x3_d, x3_pd_[size_t(g)], blk, yp);
        } else {
            const auto * W = reinterpret_cast<const uint8_t *>(grp.block + off_d_w);
            const auto * A = desc.piece[5] ? reinterpret_cast<const uint8_t *>(grp.block + off_d_a) : nullptr;
            auto get_xq = [&](int k) { return &kq_a_[size_t(grp.off + k)]; };
            auto get_y = [&](int k) { return ytmp[k]; };
            if (rd.kind == ProjKind::IqBank) {
                run_iq_bank_rows(rd, W, A, F, r0, r0 + rc, grp.nt, get_xq,
                                 [&](int k) { return rd.uses_q8 ? nullptr : (act_.data() + size_t(grp.off + k) * size_t(F)); },
                                 get_y);
            } else {
                run_kq_rows(rd.type, W, A, F, r0, r0 + rc, grp.nt, get_xq, get_y);
            }
        }
        for (int k = 0; k < grp.nt; ++k) {
            uint16_t * dst = out_bf16 + size_t(grp.out_row[k]) * size_t(H_) + size_t(r0);
            f2bf_row(ytmp[k], dst, rc);
        }
    });
    if (do_prof) stage_prof_->s3_dn_ms += sms(t_ns3_0, SClock::now());
}

}  // namespace tqllm
