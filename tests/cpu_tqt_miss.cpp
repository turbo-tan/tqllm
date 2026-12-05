// Unit tests and optional microbenchmark (--bench) for GGML_TQT (type 306, tqt-c2-v1)
// CPU expert-miss decode and hybrid-aware CPU affinity in CpuMissPool.
#include "fn_cpu_experts.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool ok, const std::string & msg) {
    if (!ok) throw std::runtime_error("cpu_tqt_miss FAIL: " + msg);
}

struct TqtMatrix {
    int rows = 0, cols = 0;
    std::vector<uint8_t> raw;     // [rows][cols / 128][66]
    std::vector<uint8_t> codes;   // [rows][cols / 2]
    std::vector<uint16_t> scales; // [rows][cols / 128]
};

TqtMatrix make_tqt_matrix(int rows, int cols, std::mt19937 & rng, bool edge_patterns = false) {
    check(cols % 128 == 0, "cols must be a multiple of 128");
    const int nb = cols / 128;
    TqtMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.raw.resize(size_t(rows) * size_t(nb) * 66);
    m.codes.resize(size_t(rows) * size_t(cols / 2));
    m.scales.resize(size_t(rows) * size_t(nb));
    std::uniform_real_distribution<float> sdist(0.01f, 0.25f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float sign = (rng() & 1u) ? 1.f : -1.f;
            const __half hs_h = __float2half_rn(sign * sdist(rng));
            uint16_t hs = 0;
            std::memcpy(&hs, &hs_h, 2);
            const size_t g = size_t(r) * size_t(nb) + size_t(b);
            m.scales[g] = hs;
            uint8_t * raw_blk = m.raw.data() + g * 66;
            uint8_t * code_blk = m.codes.data() + g * 64;
            std::memcpy(raw_blk, &hs, 2);
            if (edge_patterns && r < 6) {
                if (r == 0) {
                    // Only wraparound bytes 0, 1, 62, 63 non-zero
                    std::memset(code_blk, 0, 64);
                    code_blk[0] = 0xA5;
                    code_blk[1] = 0x3C;
                    code_blk[62] = 0xF1;
                    code_blk[63] = 0x8E;
                } else if (r == 1) {
                    std::memset(code_blk, 0xFF, 64);
                } else if (r == 2) {
                    std::memset(code_blk, 0x00, 64);
                } else if (r == 3) {
                    for (int j = 0; j < 64; ++j) code_blk[j] = uint8_t(j * 5 + 3);
                } else if (r == 4) {
                    // Isolate top 2 bits of byte 0 and byte 1 feeding pairs 62 and 63
                    std::memset(code_blk, 0, 64);
                    code_blk[0] = 0xFF;
                    code_blk[1] = 0x03;
                    code_blk[62] = 0x80;
                    code_blk[63] = 0xFF;
                } else {
                    for (int j = 0; j < 64; ++j) code_blk[j] = uint8_t((j & 1) ? 0xAA : 0x55);
                }
            } else {
                for (int j = 0; j < 64; ++j) code_blk[j] = uint8_t(rng() & 0xFFu);
            }
            std::memcpy(raw_blk + 2, code_blk, 64);
        }
    }
    return m;
}

void unrot128_ref(float * v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) {
        const float s = ((kCpuTqtS1[i >> 5] >> (i & 31)) & 1u) ? -1.f : 1.f;
        v[i] = v[i] * kCpuTqtInvSqrt128 * s;
    }
}

void test_rot128() {
    std::mt19937 rng(101);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> in(2048), out_sc(2048), out_fast(2048), back(2048);
    for (float & v : in) v = nd(rng);
    for (int b = 0; b < 2048; b += 128) {
        cpu_rot128_scalar(in.data() + b, out_sc.data() + b);
        cpu_rot128(in.data() + b, out_fast.data() + b);
        std::memcpy(back.data() + b, out_fast.data() + b, 128 * sizeof(float));
        unrot128_ref(back.data() + b);
    }
    float max_diff = 0.f, max_inv_err = 0.f;
    for (size_t i = 0; i < in.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(out_sc[i] - out_fast[i]));
        max_inv_err = std::max(max_inv_err, std::fabs(in[i] - back[i]));
    }
    check(max_diff < 1e-6f, "cpu_rot128 fast vs scalar diff " + std::to_string(max_diff));
    check(max_inv_err < 1e-5f, "cpu_rot128 roundtrip error " + std::to_string(max_inv_err));
    std::printf("  rot128: PASS (fast vs scalar max_err=%.3g, inv max_err=%.3g, avx2=%d)\n",
                double(max_diff), double(max_inv_err), int(cpu_tqt_has_avx2()));
}

void test_tqt_kernels_shape(int rows, int cols, std::mt19937 & rng) {
    const TqtMatrix mat = make_tqt_matrix(rows, cols, rng, /*edge_patterns=*/true);
    const int nb = cols / 128;
    const int max_nc = 10;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x_plain(size_t(max_nc) * size_t(cols)), x_rot(size_t(max_nc) * size_t(cols));
    for (float & v : x_plain) v = __half2float(__float2half_rn(nd(rng)));
    for (int c = 0; c < max_nc; ++c) {
        for (int b = 0; b < nb; ++b)
            cpu_rot128(x_plain.data() + size_t(c) * cols + b * 128, x_rot.data() + size_t(c) * cols + b * 128);
    }

    // Reference weights via dequantize_host(GGML_TQT) (rotated basis) and unrotated plain basis.
    std::vector<float> w_rot(size_t(rows) * size_t(cols)), w_plain(size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) {
        tqllm::dequantize_host(tqllm::GGML_TQT, mat.raw.data() + size_t(r) * size_t(nb) * 66,
                               w_rot.data() + size_t(r) * size_t(cols), cols);
        std::memcpy(w_plain.data() + size_t(r) * size_t(cols), w_rot.data() + size_t(r) * size_t(cols),
                    size_t(cols) * sizeof(float));
        for (int b = 0; b < nb; ++b) unrot128_ref(w_plain.data() + size_t(r) * size_t(cols) + b * 128);
    }

    const int ncs[] = {1, 2, 3, 4, 5, 6, 7, 10};
    double worst_vs_scalar = 0.0, worst_vs_deq = 0.0, worst_vs_plain = 0.0;
    const int check_rows = std::min(rows, 64);
    for (int nc : ncs) {
        const float * xrc[16];
        for (int c = 0; c < nc; ++c) xrc[c] = x_rot.data() + size_t(c) * size_t(cols);
        for (int r = 0; r < check_rows; ++r) {
            // Test first 32 rows (includes edge patterns 0..5) and last rows of the matrix.
            const int rr = r < 32 ? r : (rows - (check_rows - r));
            float out_packed[16], out_raw[16], out_sc_packed[16], out_sc_raw[16];
            const uint8_t * prow = mat.codes.data() + size_t(rr) * size_t(cols / 2);
            const uint16_t * srow = mat.scales.data() + size_t(rr) * size_t(nb);
            const uint8_t * rrow = mat.raw.data() + size_t(rr) * size_t(nb) * 66;
            cpu_dot_tqt_packed_mc(prow, srow, xrc, nc, nb, out_packed);
            cpu_dot_tqt_raw_mc(rrow, xrc, nc, nb, out_raw);
            cpu_dot_tqt_packed_scalar_mc(prow, srow, xrc, nc, nb, out_sc_packed);
            cpu_dot_tqt_raw_scalar_mc(rrow, xrc, nc, nb, out_sc_raw);
            for (int c = 0; c < nc; ++c) {
                double ref_deq = 0.0, ref_plain = 0.0;
                const float * wr = w_rot.data() + size_t(rr) * size_t(cols);
                const float * wp = w_plain.data() + size_t(rr) * size_t(cols);
                const float * xp = x_plain.data() + size_t(c) * size_t(cols);
                for (int k = 0; k < cols; ++k) {
                    ref_deq += double(wr[k]) * double(xrc[c][k]);
                    ref_plain += double(wp[k]) * double(xp[k]);
                }
                check(std::fabs(out_packed[c] - out_raw[c]) < 1e-6f, "packed vs raw mismatch");
                check(std::fabs(out_sc_packed[c] - out_sc_raw[c]) < 1e-6f, "scalar packed vs raw mismatch");
                worst_vs_scalar = std::max(worst_vs_scalar, double(std::fabs(out_packed[c] - out_sc_packed[c])));
                worst_vs_deq = std::max(worst_vs_deq, std::fabs(double(out_packed[c]) - ref_deq));
                worst_vs_plain = std::max(worst_vs_plain, std::fabs(double(out_packed[c]) - ref_plain));
            }
        }
    }
    check(worst_vs_scalar < 1e-4, "AVX2 vs scalar error too large: " + std::to_string(worst_vs_scalar));
    check(worst_vs_deq < 1e-4, "kernel vs dequantize_host error too large: " + std::to_string(worst_vs_deq));
    check(worst_vs_plain < 1e-4, "kernel vs plain-basis oracle error too large: " + std::to_string(worst_vs_plain));
    std::printf("  shape %dx%d: PASS (vs_scalar=%.3g, vs_dequant=%.3g, vs_plain=%.3g)\n",
                rows, cols, worst_vs_scalar, worst_vs_deq, worst_vs_plain);
}

void test_wraparound_pairs() {
    // Explicitly test pairs p=62 and p=63 (bytes 62, 63, 0, 1) with a unit impulse at positions 124..127.
    std::mt19937 rng(2026);
    const TqtMatrix mat = make_tqt_matrix(16, 128, rng, /*edge_patterns=*/true);
    for (int r = 0; r < 16; ++r) {
        float w_ref[128];
        tqllm::dequantize_host(tqllm::GGML_TQT, mat.raw.data() + size_t(r) * 66, w_ref, 128);
        for (int idx : {0, 1, 2, 3, 122, 123, 124, 125, 126, 127}) {
            float e[128] = {};
            e[idx] = 1.f;
            const float * xrc[1] = {e};
            float got_packed = 0.f, got_raw = 0.f, got_sc = 0.f;
            cpu_dot_tqt_packed_mc(mat.codes.data() + size_t(r) * 64, mat.scales.data() + r, xrc, 1, 1, &got_packed);
            cpu_dot_tqt_raw_mc(mat.raw.data() + size_t(r) * 66, xrc, 1, 1, &got_raw);
            cpu_dot_tqt_packed_scalar_mc(mat.codes.data() + size_t(r) * 64, mat.scales.data() + r, xrc, 1, 1, &got_sc);
            check(std::fabs(got_packed - w_ref[idx]) < 1e-6f,
                  "wraparound packed mismatch row=" + std::to_string(r) + " idx=" + std::to_string(idx));
            check(std::fabs(got_raw - w_ref[idx]) < 1e-6f,
                  "wraparound raw mismatch row=" + std::to_string(r) + " idx=" + std::to_string(idx));
            check(std::fabs(got_sc - w_ref[idx]) < 1e-6f,
                  "wraparound scalar mismatch row=" + std::to_string(r) + " idx=" + std::to_string(idx));
        }
    }
    std::printf("  wraparound_pairs (bytes 62..63 -> 0..1): PASS\n");
}

void test_affinity() {
    // 1. Synthetic hybrid 8P/16T + 16E topology (two 6.0 GHz favored P-cores, six 5.7 GHz P-cores, sixteen 4.4 GHz E-cores).
    std::vector<CpuTopoEntry> hybrid;
    for (int p = 0; p < 8; ++p) {
        const uint64_t freq = (p == 4 || p == 5) ? 6000000ULL : 5700000ULL;
        hybrid.push_back({2 * p, 0, 4 * p, freq});
        hybrid.push_back({2 * p + 1, 0, 4 * p, freq});
    }
    for (int e = 0; e < 16; ++e) hybrid.push_back({16 + e, 0, 32 + e, 4400000ULL});

    const CpuAffinityPlan plan = plan_cpu_miss_affinity(hybrid);
    check(plan.host_cpu == 0, "hybrid host_cpu expected 0, got " + std::to_string(plan.host_cpu));
    check(plan.workers.size() == 32, "hybrid worker list size expected 32");
    // First 2 workers: 6.0 GHz favored P-cores (8, 10).
    check(plan.workers[0] == 8 && plan.workers[1] == 10, "expected 6.0 GHz P-cores 8, 10 first");
    // Next 5 workers: remaining non-host 5.7 GHz P-cores (2, 4, 6, 12, 14).
    const std::vector<int> exp_p = {2, 4, 6, 12, 14};
    for (size_t i = 0; i < exp_p.size(); ++i)
        check(plan.workers[2 + i] == exp_p[i], "expected P-core at worker " + std::to_string(2 + i));
    // Next 16 workers: E-cores 16..31.
    for (int e = 0; e < 16; ++e)
        check(plan.workers[size_t(7 + e)] == 16 + e, "expected E-core at worker " + std::to_string(7 + e));
    // Next: host CPU 0 (only if > 23 workers).
    check(plan.workers[23] == 0, "expected host CPU 0 after all other physical cores");
    // Then non-host SMT siblings (9, 11 first at 6.0 GHz, then 3, 5, 7, 13, 15), then host SMT sibling 1 last.
    check(plan.workers[24] == 9 && plan.workers[25] == 11, "expected 6.0 GHz SMT siblings 9, 11 first in SMT tier");
    check(plan.workers[31] == 1, "expected host core SMT sibling 1 last");

    // 2. Restricted allowed mask excluding CPU 0 (e.g. taskset -c 4-7,16-19).
    std::vector<CpuTopoEntry> subset;
    for (const auto & e : hybrid)
        if ((e.cpu >= 4 && e.cpu <= 7) || (e.cpu >= 16 && e.cpu <= 19)) subset.push_back(e);
    const CpuAffinityPlan sub_plan = plan_cpu_miss_affinity(subset);
    check(sub_plan.host_cpu == 4, "restricted host_cpu expected 4");
    check(sub_plan.workers.size() == 8, "restricted worker size expected 8");
    check(sub_plan.workers[0] == 6, "restricted first worker expected P-core 6");
    check(sub_plan.workers[1] == 16 && sub_plan.workers[4] == 19, "restricted E-cores 16..19 expected next");
    check(sub_plan.workers[5] == 4, "restricted host CPU 4 expected after physical cores");
    check(sub_plan.workers[6] == 7 && sub_plan.workers[7] == 5, "restricted SMT 7 then host SMT 5 expected last");

    // 3. Fallback when sysfs frequency / core_id unavailable (all freq=0, core_id=cpu).
    std::vector<CpuTopoEntry> fb = {{2, 0, 2, 0}, {3, 0, 3, 0}, {4, 0, 4, 0}, {5, 0, 5, 0}};
    const std::vector<int> fb_workers = pick_cpu_miss_affinity(fb);
    check(fb_workers == std::vector<int>({3, 4, 5, 2}), "sequential fallback order mismatch");

    // 4. Real host discovery check (must respect current process affinity mask).
#ifdef __linux__
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    check(pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed) == 0, "pthread_getaffinity_np failed");
    int allowed_cnt = 0;
    for (int c = 0; c < CPU_SETSIZE; ++c) allowed_cnt += CPU_ISSET(c, &allowed) ? 1 : 0;
    const CpuAffinityPlan real_plan = discover_cpu_miss_affinity();
    check(int(real_plan.workers.size()) == allowed_cnt, "real discovery count differs from allowed mask");
    check(real_plan.host_cpu >= 0 && CPU_ISSET(real_plan.host_cpu, &allowed), "real host_cpu outside allowed mask");
    std::set<int> uniq;
    for (int c : real_plan.workers) {
        check(CPU_ISSET(c, &allowed), "discovered worker CPU outside allowed mask");
        check(uniq.insert(c).second, "duplicate CPU in discovered affinity plan");
    }
    std::printf("  affinity: PASS (host=%d, first 7 workers=[", real_plan.host_cpu);
    for (size_t i = 0; i < std::min<size_t>(7, real_plan.workers.size()); ++i)
        std::printf("%s%d", i ? "," : "", real_plan.workers[i]);
    std::printf("], total=%zu)\n", real_plan.workers.size());
#else
    std::printf("  affinity (synthetic): PASS\n");
#endif
}

#if defined(__x86_64__)
void test_pool_end_to_end() {
    constexpr int H = 2048, FF = 512, n_experts = 2;
    std::mt19937 rng(4242);
    struct Expert { TqtMatrix g, u, d; };
    std::vector<Expert> ex;
    for (int e = 0; e < n_experts; ++e)
        ex.push_back({make_tqt_matrix(FF, H, rng, e == 0), make_tqt_matrix(FF, H, rng, false), make_tqt_matrix(H, FF, rng, e == 0)});

    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(size_t(6) * H);
    for (float & v : x) v = nd(rng);

    // Reference FFN matching CpuMissPool precision stages:
    // fp16-rounded x -> rot128 -> gate/up dot -> bf16 round -> silu*up -> fp16 round -> rot128 -> down dot -> bf16 round.
    auto run_ref = [&](const Expert & e, int nc) {
        std::vector<float> xr_plain(size_t(nc) * H), xr_rot(size_t(nc) * H);
        for (size_t i = 0; i < xr_plain.size(); ++i) xr_plain[i] = __half2float(__float2half_rn(x[i]));
        for (int c = 0; c < nc; ++c)
            for (int b = 0; b < H; b += 128)
                cpu_rot128_scalar(xr_plain.data() + size_t(c) * H + b, xr_rot.data() + size_t(c) * H + b);

        std::vector<float> act(size_t(nc) * FF);
        std::vector<float> wg(H), wu(H);
        for (int r = 0; r < FF; ++r) {
            tqllm::dequantize_host(tqllm::GGML_TQT, e.g.raw.data() + size_t(r) * (H / 128) * 66, wg.data(), H);
            tqllm::dequantize_host(tqllm::GGML_TQT, e.u.raw.data() + size_t(r) * (H / 128) * 66, wu.data(), H);
            for (int c = 0; c < nc; ++c) {
                double sg = 0.0, su = 0.0;
                const float * xc = xr_rot.data() + size_t(c) * H;
                for (int k = 0; k < H; ++k) { sg += double(wg[k]) * double(xc[k]); su += double(wu[k]) * double(xc[k]); }
                const float gv = __bfloat162float(__float2bfloat16_rn(float(sg)));
                const float uv = __bfloat162float(__float2bfloat16_rn(float(su)));
                act[size_t(c) * FF + r] = __half2float(__float2half_rn(gv / (1.f + std::exp(-gv)) * uv));
            }
        }
        std::vector<float> act_rot(size_t(nc) * FF);
        for (int c = 0; c < nc; ++c)
            for (int b = 0; b < FF; b += 128)
                cpu_rot128_scalar(act.data() + size_t(c) * FF + b, act_rot.data() + size_t(c) * FF + b);

        std::vector<float> out(size_t(nc) * H), wd(FF);
        for (int r = 0; r < H; ++r) {
            tqllm::dequantize_host(tqllm::GGML_TQT, e.d.raw.data() + size_t(r) * (FF / 128) * 66, wd.data(), FF);
            for (int c = 0; c < nc; ++c) {
                double sd = 0.0;
                const float * ac = act_rot.data() + size_t(c) * FF;
                for (int k = 0; k < FF; ++k) sd += double(wd[k]) * double(ac[k]);
                out[size_t(c) * H + r] = __bfloat162float(__float2bfloat16_rn(float(sd)));
            }
        }
        return out;
    };

    CpuMissPool pool(4, H, FF);
    for (int nc : {1, 6}) {
        std::vector<std::vector<float>> refs;
        for (int e = 0; e < n_experts; ++e) refs.push_back(run_ref(ex[size_t(e)], nc));
        // Test packed (tiled=true and tiled=false -- TQT is never tiled, so j.tiled must be ignored!) and raw 66B layout.
        for (int mode = 0; mode < 3; ++mode) {
            const bool packed = mode < 2;
            const bool tiled = mode == 1;
            std::vector<CpuMissPool::Job> jobs;
            for (int e = 0; e < n_experts; ++e) {
                CpuMissPool::Job j;
                const TqtMatrix * ms[3] = {&ex[size_t(e)].g, &ex[size_t(e)].u, &ex[size_t(e)].d};
                for (int m = 0; m < 3; ++m) {
                    j.w[m] = packed ? nullptr : reinterpret_cast<const char *>(ms[m]->raw.data());
                    j.type[m] = tqllm::GGML_TQT;
                    j.row_bytes[m] = size_t(ms[m]->cols / 128) * 66;
                    if (packed) {
                        j.dev[m] = reinterpret_cast<const char *>(ms[m]->codes.data());
                        j.aux[m] = reinterpret_cast<const char *>(ms[m]->scales.data());
                        j.fmt[m] = -1;
                    }
                }
                j.tiled = tiled;
                for (int c = 0; c < nc; ++c) j.cols_t[j.ncols++] = c;
                jobs.push_back(j);
            }
            std::vector<__nv_bfloat16> out(size_t(n_experts) * size_t(nc) * H);
            pool.start(x.data(), nc, std::move(jobs), out.data());
            pool.wait();
            float max_err = 0.f, max_ref = 0.f;
            for (int e = 0; e < n_experts; ++e) {
                const auto & ref = refs[size_t(e)];
                for (size_t q = 0; q < ref.size(); ++q) {
                    const float got = __bfloat162float(out[size_t(e) * size_t(nc) * H + q]);
                    max_err = std::max(max_err, std::fabs(got - ref[q]));
                    max_ref = std::max(max_ref, std::fabs(ref[q]));
                }
            }
            // Output is BF16 (~0.4% ULP), so 1 ULP difference on a near-tie in gate/up/down is <= 0.01 * max_ref.
            check(max_err <= std::max(1e-3f, 2e-2f * max_ref),
                  "pool FFN mismatch nc=" + std::to_string(nc) + " mode=" + std::to_string(mode) +
                  " err=" + std::to_string(max_err) + " ref=" + std::to_string(max_ref));
        }
    }
    std::printf("  CpuMissPool TQT FFN end-to-end (packed/tiled/raw, nc=1,6): PASS\n");
}

void run_bench() {
    constexpr int H = 2048, FF = 512, kExperts = 64;  // 64 experts x ~1.57 MB = ~100 MB (> L3 cache)
    std::mt19937 rng(12345);
    struct Expert { TqtMatrix g, u, d; };
    std::vector<Expert> ex;
    ex.reserve(kExperts);
    for (int e = 0; e < kExperts; ++e)
        ex.push_back({make_tqt_matrix(FF, H, rng), make_tqt_matrix(FF, H, rng), make_tqt_matrix(H, FF, rng)});

    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(size_t(6) * H);
    for (float & v : x) v = nd(rng);

    using clk = std::chrono::steady_clock;
    std::printf("\n=== TQT CpuMissPool Microbenchmark (Qwen4-35B-A3B shape H=%d, FF=%d, %d experts > L3, avx2=%d) ===\n",
                H, FF, kExperts, int(cpu_tqt_has_avx2()));
    for (int threads : {1, 4, 7}) {
        CpuMissPool pool(threads, H, FF);
        for (int nc : {1, 6}) {
            for (int k : {1, 4}) {
                std::vector<__nv_bfloat16> out(size_t(k) * size_t(nc) * H);
                auto run_pass = [&] {
                    int calls = 0;
                    const auto t0 = clk::now();
                    for (int base = 0; base + k <= kExperts; base += k, ++calls) {
                        std::vector<CpuMissPool::Job> jobs;
                        jobs.reserve(size_t(k));
                        for (int q = 0; q < k; ++q) {
                            const Expert & e = ex[size_t(base + q)];
                            CpuMissPool::Job j;
                            const TqtMatrix * ms[3] = {&e.g, &e.u, &e.d};
                            for (int m = 0; m < 3; ++m) {
                                j.w[m] = reinterpret_cast<const char *>(ms[m]->raw.data());
                                j.type[m] = tqllm::GGML_TQT;
                                j.row_bytes[m] = size_t(ms[m]->cols / 128) * 66;
                                j.dev[m] = reinterpret_cast<const char *>(ms[m]->codes.data());
                                j.aux[m] = reinterpret_cast<const char *>(ms[m]->scales.data());
                                j.fmt[m] = -1;
                            }
                            for (int c = 0; c < nc; ++c) j.cols_t[j.ncols++] = c;
                            jobs.push_back(j);
                        }
                        pool.start(x.data(), nc, std::move(jobs), out.data());
                        pool.wait();
                    }
                    const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
                    return us / double(calls * k);
                };
                // Warmup pass, then take median of 3 passes.
                (void) run_pass();
                double times[3];
                for (int r = 0; r < 3; ++r) times[r] = run_pass();
                std::sort(times, times + 3);
                std::printf("  threads=%d nc=%d experts_per_call=%d: %.1f us/expert (%.1f us/call)\n",
                            threads, nc, k, times[1], times[1] * k);
            }
        }
    }
}
#endif

}  // namespace

int main(int argc, char ** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") bench = true;

    std::printf("cpu_tqt_miss:\n");
    test_affinity();
    test_rot128();
    test_wraparound_pairs();

    std::mt19937 rng(777);
    // Qwen4-35B-A3B shapes: gate/up (N=512, K=2048), wide (N=1024, K=2048), down (N=2048, K=512)
    test_tqt_kernels_shape(512, 2048, rng);
    test_tqt_kernels_shape(1024, 2048, rng);
    test_tqt_kernels_shape(2048, 512, rng);

#if defined(__x86_64__)
    test_pool_end_to_end();
    if (bench) run_bench();
#else
    (void) bench;
    std::printf("  CpuMissPool FFN: SKIP (x86_64 only)\n");
#endif

    std::printf("cpu_tqt_miss: PASS\n");
    return 0;
}
