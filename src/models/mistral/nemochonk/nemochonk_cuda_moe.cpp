#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "debug.hpp"
#include "device_caps.hpp"
#include "device_free_cuda.hpp"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "moe_kernels.cuh"
#include "nemochonk_kernels.cuh"
#include "os_file.hpp"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>

namespace tqllm {
using namespace tqllm_cuda;

namespace {

struct CpuLanePinGuard {
    MixedExpertCache * bank = nullptr;
    HostExpertTier::CpuLaneFetch * fetch = nullptr;
    bool fetched = false;
    ~CpuLanePinGuard() {
        if (bank && fetch && !fetched) bank->abort_cpu_lane_fetch(*fetch);
        if (bank) bank->release_host_tier_pins();
    }
};

// Ensures any staged transient-scratch group (0 or 1) is waited on and released before HostTier pins are
// dropped or the next wave/layer reuses the scratch bank, even on fallback (`!did_res_first`) or exceptions.
struct TransientScratchGuard {
    MixedExpertCache * cache = nullptr;
    bool active[2] = {false, false};
    explicit TransientScratchGuard(MixedExpertCache * c) noexcept : cache(c) {}
    TransientScratchGuard(const TransientScratchGuard &) = delete;
    TransientScratchGuard & operator=(const TransientScratchGuard &) = delete;
    TransientScratchGuard(TransientScratchGuard &&) = delete;
    TransientScratchGuard & operator=(TransientScratchGuard &&) = delete;
    void mark_staged(int g) noexcept {
        if (g == 0 || g == 1) active[g] = true;
    }
    void release(int g) {
        if (g != 0 && g != 1) return;
        active[g] = false;
        if (cache) cache->release_transient_scratch(g);
    }
    void release_all() {
        for (int g = 0; g < 2; ++g) {
            if (!active[g]) continue;
            active[g] = false;
            if (cache) {
                cache->wait_transient_scratch(g);
                cache->release_transient_scratch(g);
            }
        }
    }
    ~TransientScratchGuard() {
        if (!cache || (!active[0] && !active[1])) return;
        for (int g = 0; g < 2; ++g) {
            if (!active[g]) continue;
            active[g] = false;
            try {
                cache->wait_transient_scratch(g);
                cache->release_transient_scratch(g);
            } catch (...) {}
        }
    }
};

bool nc_trace_on() {
    static const bool on = debug_on("nc_place_trace");
    return on;
}

uint64_t trace_hash(const void * p, size_t bytes) {
    uint64_t h = 1469598103934665603ull;
    const auto * b = static_cast<const unsigned char *>(p);
    for (size_t i = 0; i < bytes; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

std::string trace_ids(std::vector<int> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    std::string o;
    for (int id : v) { o += std::to_string(id); o += ','; }
    return o;
}

}  // namespace

void NemoChonkCuda::project_2mat_experts(const Mat & u, const Mat & d, const __half * xh, const int * slot_ids,
                                         int n, int topk, __nv_bfloat16 * out_b,
                                         cudaStream_t st, __nv_bfloat16 * up_b, __half * act_h) {
    const int F = cfg.ff_exp_default;
    const int L = cfg.moe_latent_dim;
    const cudaStream_t cs = st ? st : s();
    __nv_bfloat16 * ub = up_b ? up_b : expert_up_b;
    __half * ah = act_h ? act_h : expert_act_h;
    u.fmt->expert_matvec(u, xh, ub, F, slot_ids, n, topk, /*per_expert_input=*/false, cs);
    nemochonk_cuda::clamped_relu_sqr_bf16_to_half(ub, ah, n * topk * F, cfg.relu_clamp, cs);
    d.fmt->expert_matvec(d, ah, out_b, L, slot_ids, n, topk, /*per_expert_input=*/true, cs);
}

void NemoChonkCuda::project_2mat_experts_gemm(const Mat & u, const Mat & d, const __half * xh, const int * slot_ids,
                                              int n, int topk, int n_slots, __nv_bfloat16 * out_b,
                                              const int * host_counts,
                                              cudaStream_t st, __nv_bfloat16 * up_b, __half * act_h) {
    const int F = cfg.ff_exp_default;
    const int L = cfg.moe_latent_dim;
    const cudaStream_t cs = st ? st : s();
    __nv_bfloat16 * ub = up_b ? up_b : expert_up_b;
    __half * ah = act_h ? act_h : expert_act_h;
    if (!u.fmt || !d.fmt || !moe_slot_counts || !moe_slot_groups || n_slots <= 0 || n <= 0) {
        project_2mat_experts(u, d, xh, slot_ids, n, topk, out_b, cs, ub, ah);
        return;
    }
    tqllm_cuda::moe_group_slots(slot_ids, n * topk, n_slots, n, moe_slot_counts, moe_slot_groups, cs);
    const bool u_ok = host_counts
        ? u.fmt->expert_gemm_with_host_counts(u, xh, ub, F, moe_slot_counts, host_counts,
                                              moe_slot_groups, n, n_slots, topk, /*per_expert_input=*/false, cs)
        : u.fmt->expert_gemm(u, xh, ub, F, moe_slot_counts, moe_slot_groups,
                             n, n_slots, topk, /*per_expert_input=*/false, cs);
    if (!u_ok) {
        u.fmt->expert_matvec(u, xh, ub, F, slot_ids, n, topk, /*per_expert_input=*/false, cs);
    }
    nemochonk_cuda::clamped_relu_sqr_bf16_to_half(ub, ah, n * topk * F, cfg.relu_clamp, cs);
    const bool d_ok = host_counts
        ? d.fmt->expert_gemm_with_host_counts(d, ah, out_b, L, moe_slot_counts, host_counts,
                                              moe_slot_groups, n, n_slots, topk, /*per_expert_input=*/true, cs)
        : d.fmt->expert_gemm(d, ah, out_b, L, moe_slot_counts, moe_slot_groups,
                             n, n_slots, topk, /*per_expert_input=*/true, cs);
    if (!d_ok) {
        d.fmt->expert_matvec(d, ah, out_b, L, slot_ids, n, topk, /*per_expert_input=*/true, cs);
    }
}

void NemoChonkCuda::project_2mat_experts_dedup(const Mat & u, const Mat & d, const __half * xh,
                                               const std::vector<int> & slot_ids, const std::vector<int> & asg_ids,
                                               int topk, int * h_gu, int * h_dn, int * h_slots, int * h_asg,
                                               __nv_bfloat16 * out_b, int dmap_off) {
    const int ng = int(slot_ids.size());
    if (ng <= 0) return;
    const int F = cfg.ff_exp_default;
    const int L = cfg.moe_latent_dim;

    if (u.fmt && d.fmt && u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup() &&
        dmap_gu && dmap_dn && h_gu && h_dn) {
        const size_t base_el = size_t(dmap_off) * size_t(tqllm_cuda::kDedupStride);
        int * hg = h_gu + base_el;
        int * hd = h_dn + base_el;
        int * dg = dmap_gu + base_el;
        int * dd = dmap_dn + base_el;
        int n_groups = 0;
        for (int i = 0; i < ng; ++i) {
            const int slot = slot_ids[size_t(i)];
            const int dst_asg = asg_ids[size_t(i)];
            const int tok = dst_asg / topk;
            int g = -1;
            for (int j = 0; j < n_groups; ++j) {
                int * r = hg + size_t(j) * size_t(tqllm_cuda::kDedupStride);
                if (r[0] == slot && r[1] < tqllm_cuda::kDedupCols) { g = j; break; }
            }
            if (g < 0) {
                g = n_groups++;
                int * r_gu = hg + size_t(g) * size_t(tqllm_cuda::kDedupStride);
                int * r_dn = hd + size_t(g) * size_t(tqllm_cuda::kDedupStride);
                std::fill_n(r_gu, tqllm_cuda::kDedupStride, 0);
                std::fill_n(r_dn, tqllm_cuda::kDedupStride, 0);
                r_gu[0] = slot;
                r_dn[0] = slot;
            }
            int * r_gu = hg + size_t(g) * size_t(tqllm_cuda::kDedupStride);
            int * r_dn = hd + size_t(g) * size_t(tqllm_cuda::kDedupStride);
            const int c = r_gu[1]++;
            r_dn[1] = c + 1;
            r_gu[2 + c] = tok;
            r_gu[2 + tqllm_cuda::kDedupCols + c] = i;
            r_dn[2 + c] = i;
            r_dn[2 + tqllm_cuda::kDedupCols + c] = dst_asg;
        }
        const size_t map_bytes = size_t(n_groups) * size_t(tqllm_cuda::kDedupStride) * sizeof(int);
        nemochonk_check(cudaMemcpyAsync(dg, hg, map_bytes, cudaMemcpyHostToDevice, s()), "uploading dedup gu map");
        nemochonk_check(cudaMemcpyAsync(dd, hd, map_bytes, cudaMemcpyHostToDevice, s()), "uploading dedup dn map");
        u.fmt->expert_matvec_dedup(u, xh, expert_up_b, F, dg, n_groups, s());
        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, ng * F, cfg.relu_clamp, s());
        d.fmt->expert_matvec_dedup(d, expert_act_h, out_b, L, dd, n_groups, s());
        return;
    }

    if (u.type == GGML_X3 && d.type == GGML_X3 && u.fmt && d.fmt &&
        x3_dedup_groups_h && moe_slot_groups &&
        u.rows > 0 && d.rows > 0 && (u.rows % F) == 0 && (d.rows % L) == 0 && (u.rows / F) == (d.rows / L)) {
        const int n_slots = u.rows / F;
        int min_tok = std::numeric_limits<int>::max(), max_tok = -1;
        int max_asg = -1;
        bool valid_idx = true;
        for (int i = 0; i < ng; ++i) {
            const int slot = slot_ids[size_t(i)];
            const int asg = asg_ids[size_t(i)];
            if (slot < 0 || slot >= n_slots || asg < 0 || asg >= chunk * topk) { valid_idx = false; break; }
            const int tok = asg / topk;
            if (tok < min_tok) min_tok = tok;
            if (tok > max_tok) max_tok = tok;
            if (asg > max_asg) max_asg = asg;
        }
        const size_t max_grp_ints = std::min(x3_dedup_slice_ints, size_t(cfg.n_expert) * size_t(chunk));
        auto upload_x3_ring = [&](auto && fill_fn, size_t n_ints, const char * what) {
            const int r = int((x3_dedup_seq++) & uint32_t(kX3DedupRing - 1));
            if (x3_dedup_pending[size_t(r)] && x3_dedup_ev[size_t(r)]) {
                nemochonk_check(cudaEventSynchronize(x3_dedup_ev[size_t(r)].get()),
                                "waiting for prior X3 dedup ring slot");
                x3_dedup_pending[size_t(r)] = false;
            }
            int * hg = x3_dedup_groups_h + size_t(r) * x3_dedup_slice_ints;
            fill_fn(hg);
            nemochonk_check(cudaMemcpyAsync(moe_slot_groups, hg, n_ints * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), what);
            if (x3_dedup_ev[size_t(r)]) {
                nemochonk_check(cudaEventRecord(x3_dedup_ev[size_t(r)].get(), s()),
                                "recording X3 dedup H2D done");
                x3_dedup_pending[size_t(r)] = true;
            }
        };
        // For verify-sized spans (n_loc * topk <= 64, matching X3's XW_MOE_MAX_PARTS), dispatch exact-width
        // expert_matvec (xw_moe_build / xw_moe_build_dedup) with -1 masks for omitted slots: avoids x3_mul1_pmoe's
        // fixed 16-column padding (4-8x less GPU compute/partials) while keeping bit-exact decode parity.
        const int n_loc = (valid_idx && max_tok >= min_tok) ? (max_tok - min_tok + 1) : 0;
        const int slots_cnt = n_loc * topk;
        const int max_exact_n = std::min(u.fmt->max_matvec_cols(), 64 / std::max(1, topk));
        if (valid_idx && n_loc >= 1 && n_loc <= max_exact_n && size_t(slots_cnt) <= max_grp_ints) {
            const int asg_base = min_tok * topk;
            upload_x3_ring([&](int * hg) {
                std::fill_n(hg, size_t(slots_cnt), -1);
                for (int i = 0; i < ng; ++i) hg[size_t(asg_ids[size_t(i)] - asg_base)] = slot_ids[size_t(i)];
            }, size_t(slots_cnt), "uploading X3 exact-width dedup slot IDs");
            project_2mat_experts(u, d, xh + size_t(min_tok) * size_t(L), moe_slot_groups, n_loc, topk,
                                 out_b + size_t(asg_base) * size_t(L));
            return;
        }
        // Wider spans (e.g. prefill subsets with n_loc * topk > 64): grouped x3_mul1_pmoe launch.
        x3_dedup_counts.assign(size_t(n_slots), 0);
        int max_cnt = 0;
        if (valid_idx) {
            for (int i = 0; i < ng; ++i) {
                max_cnt = std::max(max_cnt, ++x3_dedup_counts[size_t(slot_ids[size_t(i)])]);
            }
        }
        if (valid_idx && size_t(n_slots) * size_t(max_cnt) <= max_grp_ints) {
            upload_x3_ring([&](int * hg) {
                x3_dedup_cursor.assign(size_t(n_slots), 0);
                for (int i = 0; i < ng; ++i) {
                    const int slot = slot_ids[size_t(i)];
                    hg[size_t(slot) * size_t(max_cnt) + size_t(x3_dedup_cursor[size_t(slot)]++)] = asg_ids[size_t(i)];
                }
            }, size_t(n_slots) * size_t(max_cnt), "uploading X3 dedup expert groups");
            const bool u_ok = u.fmt->expert_gemm_with_host_counts(
                u, xh, expert_up_b, F, nullptr, x3_dedup_counts.data(), moe_slot_groups, max_cnt, n_slots, topk,
                /*per_slot_input=*/false, s());
            if (u_ok) {
                nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h,
                                                              (max_asg + 1) * F, cfg.relu_clamp, s());
                const bool d_ok = d.fmt->expert_gemm_with_host_counts(
                    d, expert_act_h, out_b, L, nullptr, x3_dedup_counts.data(), moe_slot_groups, max_cnt, n_slots, topk,
                    /*per_slot_input=*/true, s());
                if (d_ok) return;
            }
        }
    }

    int max_tok = 0;
    for (int a : asg_ids) max_tok = std::max(max_tok, a / topk);
    int out_pos = 0;
    std::vector<int> tok_off(size_t(max_tok + 1), 0), tok_cnt(size_t(max_tok + 1), 0);
    for (int t = 0; t <= max_tok; ++t) {
        tok_off[size_t(t)] = out_pos;
        for (int i = 0; i < ng; ++i) {
            if (asg_ids[size_t(i)] / topk == t) {
                h_slots[out_pos] = slot_ids[size_t(i)];
                h_asg[out_pos] = asg_ids[size_t(i)];
                ++out_pos;
                ++tok_cnt[size_t(t)];
            }
        }
    }
    nemochonk_check(cudaMemcpyAsync(expert_ids + dmap_off, h_slots, size_t(ng) * sizeof(int), cudaMemcpyHostToDevice, s()),
                    "uploading fallback dedup slot IDs");
    nemochonk_check(cudaMemcpyAsync(decode_asg_ids + dmap_off, h_asg, size_t(ng) * sizeof(int), cudaMemcpyHostToDevice, s()),
                    "uploading fallback dedup asg IDs");
    for (int t = 0; t <= max_tok; ++t) {
        const int cnt = tok_cnt[size_t(t)];
        if (cnt <= 0) continue;
        const int off = dmap_off + tok_off[size_t(t)];
        project_2mat_experts(u, d, xh + size_t(t) * size_t(L), expert_ids + off, 1, cnt, expert_tmp_b);
        nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids + off, out_b, cnt, L, s());
    }
}

bool NemoChonkCuda::try_activate_full_bank(int mi) {
    if (!bank || !full_dev_slots || mi < 0 || size_t(mi) >= moe_full_gen.size()) return false;
    int * dev_tbl = moe_full_slot_of_dev[size_t(mi)];
    if (!dev_tbl) return false;
    if (!bank->bank_ready(mi)) {
        moe_full_gen[size_t(mi)] = 0;
        return false;
    }
    const uint64_t gen = bank->bank_gen(mi);
    if (gen != 0 && moe_full_gen[size_t(mi)] == gen) return true;
    std::vector<int> slot_of;
    if (!bank->full_bank(mi, slot_of) || slot_of.size() != size_t(cfg.n_expert)) {
        moe_full_gen[size_t(mi)] = 0;
        return false;
    }
    nemochonk_check(cudaMemcpyAsync(dev_tbl, slot_of.data(), slot_of.size() * sizeof(int),
                                    cudaMemcpyHostToDevice, s()),
                    "uploading full-bank expert slot_of table");
    synchronize();
    moe_full_gen[size_t(mi)] = gen;
    return true;
}

void NemoChonkCuda::run_full_bank_experts(int mi, int n, cudaStream_t st, __nv_bfloat16 * up_b, __half * act_h) {
    const int L = cfg.moe_latent_dim, F = cfg.ff_exp_default;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const Mat u = bank->bank_mat(mi, 1);
    const Mat d = bank->bank_mat(mi, 2);
    const int * dev_tbl = moe_full_slot_of_dev[size_t(mi)];
    const int groups = n * K;
    const cudaStream_t cs = st ? st : s();
    __nv_bfloat16 * ub = up_b ? up_b : expert_up_b;
    __half * ah = act_h ? act_h : expert_act_h;
    if (n > 1 && n <= kNemoChonkCpuSmallMax && groups <= 1024 &&
        u.fmt && d.fmt && u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup() && dmap_gu && dmap_dn) {
        tqllm_cuda::moe_dedup_maps(expert_ids, dev_tbl, groups, K, full_dev_slots, dmap_gu, dmap_dn, groups, cs);
        u.fmt->expert_matvec_dedup(u, expert_lat_h, ub, F, dmap_gu, groups, cs);
        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(ub, ah, groups * F, cfg.relu_clamp, cs);
        d.fmt->expert_matvec_dedup(d, ah, expert_down_b, L, dmap_dn, groups, cs);
        return;
    }
    tqllm_cuda::moe_dedup_maps(expert_ids, dev_tbl, groups, K, full_dev_slots, nullptr, nullptr, 0, cs);
    if (n == 1 || (u.type == GGML_X3 && d.type == GGML_X3 && n <= kNemoChonkCpuSmallMax && groups <= 128)) {
        project_2mat_experts(u, d, expert_lat_h, full_dev_slots, n, K, expert_down_b, cs, ub, ah);
        return;
    }
    project_2mat_experts_gemm(u, d, expert_lat_h, full_dev_slots, n, K, E, expert_down_b, nullptr, cs, ub, ah);
}

bool NemoChonkCuda::run_cpu_lane_misses(int mi, int n, const std::vector<int> & host_ids,
                                        bool save_verify, bool is_prefill) {
    const int K = cfg.n_expert_used, L = cfg.moe_latent_dim;
    const int total_asg = n * K;
    std::vector<int> raw_miss_ids, uniq_hit_ids;
    raw_miss_ids.reserve(size_t(total_asg));
    uniq_hit_ids.reserve(size_t(total_asg));
    for (int a = 0; a < total_asg; ++a) {
        const int id = host_ids[size_t(a)];
        if (bank->resident(mi, id)) uniq_hit_ids.push_back(id);
        else raw_miss_ids.push_back(id);
    }
    if (raw_miss_ids.empty()) return false;
    std::sort(uniq_hit_ids.begin(), uniq_hit_ids.end());
    const int n_uniq_hits = int(std::unique(uniq_hit_ids.begin(), uniq_hit_ids.end()) - uniq_hit_ids.begin());
    const int max_prom = is_prefill
        ? 0
        : (n_uniq_hits < bank->slots(mi) ? (host_tier_partial_ram ? 1 : (n == 1 ? 1 : 2)) : 0);

    std::vector<int> async_prom;
    float async_gain = 0.0f;
    const auto sync_prom = bank->plan_cpu_lane_promotions(
        mi, raw_miss_ids, n, /*defer_heat=*/save_verify, /*has_gpu_hits=*/n_uniq_hits > 0, max_prom,
        /*require_in_tier=*/bank->host_tier() != nullptr, &async_prom, &async_gain);
    auto is_prom = [&](int id) {
        return std::find(sync_prom.begin(), sync_prom.end(), id) != sync_prom.end();
    };
    std::vector<int> gpu_ids, gpu_asg, miss_ids, miss_asg;
    gpu_ids.reserve(size_t(total_asg));
    gpu_asg.reserve(size_t(total_asg));
    miss_ids.reserve(size_t(total_asg));
    miss_asg.reserve(size_t(total_asg));
    for (int a = 0; a < total_asg; ++a) {
        const int id = host_ids[size_t(a)];
        if (bank->resident(mi, id) || is_prom(id)) {
            gpu_ids.push_back(id);
            gpu_asg.push_back(a);
        } else {
            miss_ids.push_back(id);
            miss_asg.push_back(a);
        }
    }
    if (miss_ids.empty()) return false;
    std::vector<int> uniq_gpu = gpu_ids;
    std::sort(uniq_gpu.begin(), uniq_gpu.end());
    const int n_uniq_gpu = int(std::unique(uniq_gpu.begin(), uniq_gpu.end()) - uniq_gpu.begin());
    if (n_uniq_gpu > bank->slots(mi)) return false;

    const bool prof_dec = !is_prefill && debug_on("profile");
    using PClock = std::chrono::steady_clock;
    auto pms = [](PClock::time_point a, PClock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_vram0 = prof_dec ? PClock::now() : PClock::time_point{};
    // 1) Queue VRAM hits + any synchronously promoted GPU miss FIRST so s() and miss_stream stay strictly FIFO
    //    when transient GPU scratch waves are queued next; flush GPU stream before CPU threads saturate cores.
    int dmap_off = 0;
    int n_gpu_hit_1 = 0, n_gpu_prom_1 = 0;
    std::vector<int> prom_slots, prom_asg;
    Mat gpu_u{}, gpu_d{};
    if (!gpu_ids.empty()) {
        const auto slots = (n > 1 || save_verify)
            ? bank->prepare_verify(mi, gpu_ids, n, /*defer_heat=*/save_verify)
            : bank->prepare(mi, gpu_ids);
        gpu_u = bank->up();
        gpu_d = bank->down();
        const auto & gpu_missed = bank->last_missed();
        if (n == 1) {
            for (size_t i = 0; i < slots.size(); ++i) (gpu_missed[i] ? ++n_gpu_prom_1 : ++n_gpu_hit_1);
            int hi_i = 0, pi_i = n_gpu_hit_1;
            for (size_t i = 0; i < slots.size(); ++i) {
                const int dst = gpu_missed[i] ? pi_i++ : hi_i++;
                pinned_slots[dst] = slots[i];
                pinned_asg[dst] = gpu_asg[i];
            }
            const int ng = n_gpu_hit_1 + n_gpu_prom_1;
            nemochonk_check(cudaMemcpyAsync(expert_ids, pinned_slots, size_t(ng) * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), "uploading GPU subset slot IDs");
            nemochonk_check(cudaMemcpyAsync(decode_asg_ids, pinned_asg, size_t(ng) * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), "uploading GPU subset asg IDs");
            if (n_gpu_hit_1 > 0) {
                project_2mat_experts(gpu_u, gpu_d, expert_lat_h, expert_ids, 1, n_gpu_hit_1, expert_tmp_b);
                nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids, expert_down_b, n_gpu_hit_1, L, s());
            }
            dmap_off = ng;
        } else {
            std::vector<int> hit_slots, hit_asg;
            hit_slots.reserve(slots.size());
            hit_asg.reserve(slots.size());
            for (size_t i = 0; i < slots.size(); ++i) {
                if (gpu_missed[i]) {
                    prom_slots.push_back(slots[i]);
                    prom_asg.push_back(gpu_asg[i]);
                } else {
                    hit_slots.push_back(slots[i]);
                    hit_asg.push_back(gpu_asg[i]);
                }
            }
            if (!hit_slots.empty()) {
                project_2mat_experts_dedup(gpu_u, gpu_d, expert_lat_h, hit_slots, hit_asg, K,
                                           pinned_dmap_gu, pinned_dmap_dn, pinned_slots, pinned_asg, expert_down_b, 0);
                dmap_off += int(hit_slots.size());
            }
        }
        (void)cudaStreamQuery(s());
    }
    if (prof_dec) {
        dec_prof.vram_submit_ms += pms(t_vram0, PClock::now());
        dec_prof.vram_exps += uint64_t(n_uniq_gpu);
    }

    // 2) Deduplicate, pin & co-execute cold misses across GPU transient scratch (0 evictions) and CPU worker pool,
    //    streaming NVMe disk misses as ReadPool completes them.
    std::vector<int> miss_uniq_ids;
    miss_uniq_ids.reserve(miss_ids.size());
    for (int id : miss_ids) {
        if (std::find(miss_uniq_ids.begin(), miss_uniq_ids.end(), id) == miss_uniq_ids.end())
            miss_uniq_ids.push_back(id);
    }
    const size_t n_uniq = miss_uniq_ids.size();
    std::vector<std::vector<int>> asgs_of_u(n_uniq);
    for (size_t i = 0; i < miss_ids.size(); ++i) {
        const auto it = std::find(miss_uniq_ids.begin(), miss_uniq_ids.end(), miss_ids[i]);
        if (it != miss_uniq_ids.end()) asgs_of_u[size_t(it - miss_uniq_ids.begin())].push_back(miss_asg[i]);
    }

    const size_t slot_b = size_t(mi) < moe_slot_bytes.size() ? moe_slot_bytes[size_t(mi)] : 0;
    const double pcie_gbps = pcie_h2d_gbps > 0.0 ? pcie_h2d_gbps : 12.0;
    const HostTierCpuTiming * cpu_cost = (size_t(mi) < moe_cpu_cost.size() && moe_cpu_cost[size_t(mi)].valid())
                                             ? &moe_cpu_cost[size_t(mi)]
                                             : nullptr;

    if (mtp.loaded && mi == mtp.layer.moe_idx && host_tier_enabled_in_bank && host_tier &&
        host_tier->frequency_admission() && host_tier->has_layer(mi)) {
        // Keep the single MTP drafter layer hot in shared HostTier RAM so drafting avoids NVMe misses.
        for (int id : miss_uniq_ids) host_tier->credit(mi, id, 4);
    }
    std::vector<int> cpu_out_asg;
    cpu_out_asg.reserve(miss_ids.size());
    const bool trace = nc_trace_on();
    std::vector<int> tr_scr, tr_cpu;
    {
        HostExpertTier::CpuLaneFetch fetch;
        CpuLanePinGuard guard{bank.get(), &fetch, false};
        bank->begin_cpu_lane_fetch(mi, miss_uniq_ids, fetch);

        std::vector<size_t> ram_u, disk_u;
        ram_u.reserve(n_uniq);
        disk_u.reserve(n_uniq);
        for (size_t u = 0; u < n_uniq; ++u) {
            if (u < fetch.ptrs.size() && fetch.ptrs[u]) ram_u.push_back(u);
            else disk_u.push_back(u);
        }

        if (prof_dec) {
            dec_prof.ram_exps += uint64_t(ram_u.size());
            dec_prof.disk_exps += uint64_t(disk_u.size());
            if (!disk_u.empty()) {
                if (int(dec_prof.disk_by_mi.size()) < n_local_moe) dec_prof.disk_by_mi.assign(size_t(n_local_moe), 0u);
                if (mi >= 0 && mi < int(dec_prof.disk_by_mi.size())) dec_prof.disk_by_mi[size_t(mi)] += uint64_t(disk_u.size());
            }
            for (size_t u = 0; u < n_uniq; ++u) {
                const size_t k = std::min<size_t>(4u, asgs_of_u[u].size());
                ++dec_prof.nt_hist[k];
            }
        }
        const int scr_slots = (bank->host_tier() && bank->bank_ready(mi)) ? bank->transient_scratch_slots() : 0;
        const int scr_half = scr_slots / 2;
        int scr_wave_seq = 0;

        auto launch_gpu_scratch_waves = [&](const std::vector<size_t> & gpu_u) {
            if (gpu_u.empty() || scr_half <= 0) return;
            TransientScratchGuard scr_guard{bank.get()};
            const size_t n_waves = (gpu_u.size() + size_t(scr_half) - 1u) / size_t(scr_half);
            auto stage_wave = [&](size_t wi, int grp) -> MixedExpertCache::TransientScratchBatch {
                const size_t beg = wi * size_t(scr_half);
                const size_t cnt = std::min(size_t(scr_half), gpu_u.size() - beg);
                std::vector<int> we;
                std::vector<const char *> wp;
                std::vector<uint8_t> wrm;
                we.reserve(cnt);
                wp.reserve(cnt);
                const bool has_rm = !fetch.ptr_row_major.empty();
                if (has_rm) wrm.reserve(cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    const size_t u = gpu_u[beg + i];
                    we.push_back(miss_uniq_ids[u]);
                    wp.push_back(fetch.ptrs[u]);
                    if (has_rm) wrm.push_back(u < fetch.ptr_row_major.size() ? fetch.ptr_row_major[u] : 0u);
                }
                return bank->stage_transient_scratch(mi, we, wp, grp, has_rm ? wrm.data() : nullptr);
            };
            int cur_grp = (scr_wave_seq++) & 1;
            MixedExpertCache::TransientScratchBatch cur_b = stage_wave(0, cur_grp);
            scr_guard.mark_staged(cur_grp);
            for (size_t wi = 0; wi < n_waves; ++wi) {
                const int grp = cur_grp;
                int next_grp = 0;
                MixedExpertCache::TransientScratchBatch next_b{};
                if (wi + 1u < n_waves) {
                    next_grp = (scr_wave_seq++) & 1;
                    next_b = stage_wave(wi + 1u, next_grp);
                    scr_guard.mark_staged(next_grp);
                }
                const size_t beg = wi * size_t(scr_half);
                const size_t cnt = std::min(size_t(scr_half), gpu_u.size() - beg);
                std::vector<int> w_slots, w_asg;
                w_slots.reserve(cnt * size_t(n));
                w_asg.reserve(cnt * size_t(n));
                for (size_t i = 0; i < cnt; ++i) {
                    const int slot = cur_b.slot_base + int(i);
                    for (int a : asgs_of_u[gpu_u[beg + i]]) {
                        w_slots.push_back(slot);
                        w_asg.push_back(a);
                    }
                }
                bank->wait_transient_scratch(grp);
                project_2mat_experts_dedup(cur_b.up, cur_b.down, expert_lat_h, w_slots, w_asg, K,
                                           pinned_dmap_gu, pinned_dmap_dn, pinned_slots + dmap_off,
                                           pinned_asg + dmap_off, expert_down_b, dmap_off);
                dmap_off += int(w_asg.size());
                scr_guard.release(grp);
                if (wi + 1u < n_waves) {
                    cur_b = next_b;
                    cur_grp = next_grp;
                }
            }
            (void)cudaStreamQuery(s());
            if (bank_miss_stream) (void)cudaStreamQuery(bank_miss_stream);
        };

        std::vector<size_t> gpu_scr_u, cpu_ram_u;
        const bool sparse_down = (size_t(mi) < moe_cpu_desc.size() && moe_cpu_desc[size_t(mi)].down_col_major);
        const size_t min_scr_ram = sparse_down ? (host_tier_partial_ram ? 2u : 5u) : 1u;
        // With sparse column-major down, moving an expert from sparse CPU (~6.7-8.0 MB DDR) to GPU scratch
        // (11.1 MB PCIe DMA from DDR) contends on DDR4 and slows CPU workers unless nt >= 4.
        int max_ram_nt = 0;
        for (size_t u : ram_u) max_ram_nt = std::max(max_ram_nt, int(asgs_of_u[u].size()));
        const bool allow_scr = (!sparse_down || is_prefill || max_ram_nt >= 4);
        if (allow_scr && scr_half > 0 && slot_b > 0 && ram_u.size() >= min_scr_ram) {
            std::vector<int> counts(ram_u.size());
            for (size_t i = 0; i < ram_u.size(); ++i) counts[i] = int(asgs_of_u[ram_u[i]].size());
            const double prom_ms = double(sync_prom.size()) * (double(slot_b) / (pcie_gbps * 1.0e6));
            // In Shortcut-MoE, route_ev fires before Mixer + Shared (~0.10 ms), so transient-scratch
            // PCIe H2D DMAs on bank_miss_stream overlap behind Mixer + Shared + VRAM Hits.
            const double overlap_credit = (!sparse_down && !is_prefill)
                ? std::min(0.24, 0.10 + 0.012 * double(n_uniq_hits) * (1.0 + 0.15 * double(std::max(0, n - 1))))
                : 0.0;
            const double gpu_pre_ms = (gpu_ids.empty() ? 0.0 : 0.03) + prom_ms;
            const auto part = host_tier_partition_cpu_gpu_misses(
                counts, slot_b, cpu_exec->threads(), pcie_gbps, gpu_pre_ms, overlap_credit, 64, cpu_cost, host_ddr_gbps);
            gpu_scr_u.reserve(part.gpu_idx.size());
            cpu_ram_u.reserve(part.cpu_idx.size());
            for (int idx : part.gpu_idx) gpu_scr_u.push_back(ram_u[size_t(idx)]);
            for (int idx : part.cpu_idx) cpu_ram_u.push_back(ram_u[size_t(idx)]);
        } else {
            cpu_ram_u = std::move(ram_u);
        }

        // 2a) Launch GPU transient-scratch waves BEFORE CPU execution so PCIe H2D + GPU GEMV overlap with CPU!
        if (trace) {
            for (size_t u : gpu_scr_u) tr_scr.push_back(miss_uniq_ids[u]);
            for (size_t u : cpu_ram_u) tr_cpu.push_back(miss_uniq_ids[u]);
            for (size_t u : disk_u) tr_cpu.push_back(-1 - miss_uniq_ids[u]);
        }
        if (prof_dec) dec_prof.gpu_scr_exps += uint64_t(gpu_scr_u.size());
        launch_gpu_scratch_waves(gpu_scr_u);

        // 2b) Run CPU RAM-hit misses while GPU runs VRAM hits + transient scratch waves in parallel
        bool x_ready = false;
        auto ensure_cpu_x = [&]() {
            if (x_ready) return;
            const auto t_xs0 = prof_dec ? PClock::now() : PClock::time_point{};
            if (cpu_out_pending && cpu_out_ev) {
                nemochonk_check(cudaEventSynchronize(cpu_out_ev.get()), "waiting for prior CPU-lane output upload");
                cpu_out_pending = false;
            }
            const size_t x_elems = size_t(n) * size_t(L);
            if (cpu_x_f32.size() < x_elems) cpu_x_f32.resize(x_elems);
            HostTierCpuExec::f16_to_f32(reinterpret_cast<const uint16_t *>(pinned_cpu_x), cpu_x_f32.data(), x_elems);
            if (prof_dec) dec_prof.cpu_x_sync_ms += pms(t_xs0, PClock::now());
            x_ready = true;
        };

        struct StageProfGuard {
            HostTierCpuExec * exec;
            ~StageProfGuard() noexcept {
                if (exec) exec->set_stage_prof(nullptr);
            }
        } sp_guard{prof_dec ? cpu_exec.get() : nullptr};
        if (prof_dec) cpu_exec->set_stage_prof(&dec_prof.cpu_stage);

        std::vector<HostTierCpuAssignment> ram_asgs;
        ram_asgs.reserve(miss_ids.size());
        for (size_t u : cpu_ram_u) {
            const int id = miss_uniq_ids[u];
            const char * ptr = fetch.ptrs[u];
            for (int a : asgs_of_u[u]) {
                ram_asgs.push_back({a / K, int(cpu_out_asg.size()), id, ptr});
                cpu_out_asg.push_back(a);
            }
        }
        if (!ram_asgs.empty()) {
            const auto t_ram0 = prof_dec ? PClock::now() : PClock::time_point{};
            ensure_cpu_x();
            cpu_exec->run(moe_cpu_desc[size_t(mi)], cpu_x_f32.data(), n,
                          ram_asgs.data(), int(ram_asgs.size()), pinned_cpu_out);
            if (prof_dec) {
                const double dt = pms(t_ram0, PClock::now());
                dec_prof.cpu_ram_ms += dt;
                if (disk_u.empty()) {
                    dec_prof.cpu_ram_nodisk_ms += dt;
                    dec_prof.ram_nodisk_exps += uint64_t(cpu_ram_u.size());
                } else {
                    dec_prof.cpu_ram_withdisk_ms += dt;
                    dec_prof.ram_withdisk_exps += uint64_t(cpu_ram_u.size());
                }
            }
        }

        // 2c) Stream completed NVMe disk misses one arrival batch at a time so CPU/GPU execution of expert i
        //     overlaps with ReadPool reading experts i+1..k in the background.
        const auto * ht = bank->host_tier();
        std::vector<HostTierCpuAssignment> disk_col_asgs, disk_row_asgs;
        disk_col_asgs.reserve(miss_ids.size());
        disk_row_asgs.reserve(miss_ids.size());
        auto execute_disk_batch = [&](const std::vector<size_t> & batch_u) {
            if (batch_u.empty()) return;
            std::vector<size_t> disk_pinned_u, disk_cpu_u;
            disk_pinned_u.reserve(batch_u.size());
            disk_cpu_u.reserve(batch_u.size());
            for (size_t u : batch_u) {
                const int id = miss_uniq_ids[u];
                const char * blk = fetch.ptrs[u];
                if (scr_half > 0 && slot_b > 0 && ht && ht->peek_ptr(mi, id) == blk)
                    disk_pinned_u.push_back(u);
                else
                    disk_cpu_u.push_back(u);
            }
            if (!disk_pinned_u.empty() && allow_scr) {
                std::vector<int> counts(disk_pinned_u.size());
                for (size_t i = 0; i < disk_pinned_u.size(); ++i) counts[i] = int(asgs_of_u[disk_pinned_u[i]].size());
                double cpu_pre_ms = 0.0;
                for (size_t u : disk_cpu_u) {
                    const int nt = int(asgs_of_u[u].size());
                    cpu_pre_ms += cpu_cost ? cpu_cost->estimate_ms(nt)
                                           : ((double(slot_b) / 12.0e6) * (8.0 / double(std::max(1, cpu_exec->threads()))) * 0.62);
                }
                const auto part = host_tier_partition_cpu_gpu_misses(
                    counts, slot_b, cpu_exec->threads(), pcie_gbps, 0.0, cpu_pre_ms, 64, cpu_cost, host_ddr_gbps);
                std::vector<size_t> disk_gpu_u;
                disk_gpu_u.reserve(part.gpu_idx.size());
                for (int idx : part.gpu_idx) disk_gpu_u.push_back(disk_pinned_u[size_t(idx)]);
                for (int idx : part.cpu_idx) disk_cpu_u.push_back(disk_pinned_u[size_t(idx)]);
                launch_gpu_scratch_waves(disk_gpu_u);
            } else {
                for (size_t u : disk_pinned_u) disk_cpu_u.push_back(u);
            }
            disk_col_asgs.clear();
            disk_row_asgs.clear();
            for (size_t u : disk_cpu_u) {
                const int id = miss_uniq_ids[u];
                const char * ptr = fetch.ptrs[u];
                const bool is_rm = (u < fetch.ptr_row_major.size() && fetch.ptr_row_major[u] != 0u);
                auto & dst_vec = is_rm ? disk_row_asgs : disk_col_asgs;
                for (int a : asgs_of_u[u]) {
                    dst_vec.push_back({a / K, int(cpu_out_asg.size()), id, ptr});
                    cpu_out_asg.push_back(a);
                }
            }
            if (!disk_col_asgs.empty() || !disk_row_asgs.empty()) {
                const auto t_de0 = prof_dec ? PClock::now() : PClock::time_point{};
                ensure_cpu_x();
                if (!disk_col_asgs.empty()) {
                    cpu_exec->run(moe_cpu_desc[size_t(mi)], cpu_x_f32.data(), n,
                                  disk_col_asgs.data(), int(disk_col_asgs.size()), pinned_cpu_out);
                }
                if (!disk_row_asgs.empty()) {
                    HostTierCpuLayerDesc row_desc = moe_cpu_desc[size_t(mi)];
                    row_desc.down_col_major = false;
                    cpu_exec->run(row_desc, cpu_x_f32.data(), n,
                                  disk_row_asgs.data(), int(disk_row_asgs.size()), pinned_cpu_out);
                }
                if (prof_dec) dec_prof.disk_exec_ms += pms(t_de0, PClock::now());
            }
        };

        std::vector<uint8_t> disk_handled(n_uniq, 0);
        if (fetch.async_active && fetch.miss_pos.size() > 1u) {
            std::vector<size_t> ready_u, batch_u;
            for (;;) {
                const auto t_dw0 = prof_dec ? PClock::now() : PClock::time_point{};
                const bool got = bank->take_ready_cpu_lane_misses(fetch, ready_u);
                if (prof_dec) dec_prof.disk_wait_ms += pms(t_dw0, PClock::now());
                if (!got) break;
                batch_u.clear();
                for (size_t u : ready_u) {
                    if (u < n_uniq && !disk_handled[u] && u < fetch.ptrs.size() && fetch.ptrs[u]) {
                        disk_handled[u] = 1;
                        batch_u.push_back(u);
                    }
                }
                if (!batch_u.empty()) execute_disk_batch(batch_u);
            }
        }
        const auto t_df0 = prof_dec ? PClock::now() : PClock::time_point{};
        bank->finish_cpu_lane_fetch(fetch);
        if (prof_dec) dec_prof.disk_wait_ms += pms(t_df0, PClock::now());
        guard.fetched = true;
        if (!disk_u.empty()) {
            std::vector<size_t> rem_disk_u;
            rem_disk_u.reserve(disk_u.size());
            for (size_t u : disk_u) {
                if (disk_handled[u]) continue;
                const char * ptr = (u < fetch.ptrs.size()) ? fetch.ptrs[u] : nullptr;
                if (!ptr) throw std::logic_error("nemochonk: host tier returned null block after finish_cpu_lane_fetch");
                rem_disk_u.push_back(u);
            }
            execute_disk_batch(rem_disk_u);
        }
    }  // releases host-tier pins safely

    if (n == 1 && n_gpu_prom_1 > 0) {
        bank->wait_misses();
        project_2mat_experts(gpu_u, gpu_d, expert_lat_h, expert_ids + n_gpu_hit_1, 1, n_gpu_prom_1, expert_tmp_b);
        nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids + n_gpu_hit_1, expert_down_b, n_gpu_prom_1, L, s());
    } else if (n > 1 && !prom_slots.empty()) {
        bank->wait_misses();
        project_2mat_experts_dedup(gpu_u, gpu_d, expert_lat_h, prom_slots, prom_asg, K,
                                   pinned_dmap_gu, pinned_dmap_dn, pinned_slots + dmap_off,
                                   pinned_asg + dmap_off, expert_down_b, dmap_off);
        dmap_off += int(prom_slots.size());
    }

    if (!cpu_out_asg.empty()) {
        const int nc = int(cpu_out_asg.size());
        std::copy_n(cpu_out_asg.data(), nc, pinned_cpu_asg);
        nemochonk_check(cudaMemcpyAsync(cpu_out_dev_b, pinned_cpu_out,
                                        size_t(nc) * size_t(L) * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, s()), "uploading CPU expert outputs");
        nemochonk_check(cudaMemcpyAsync(cpu_asg_dev_ids, pinned_cpu_asg, size_t(nc) * sizeof(int),
                                        cudaMemcpyHostToDevice, s()), "uploading CPU asg IDs");
        if (cpu_out_ev) {
            nemochonk_check(cudaEventRecord(cpu_out_ev.get(), s()), "recording CPU-lane output upload event");
            cpu_out_pending = true;
        }
        nemochonk_cuda::scatter_rows_bf16(cpu_out_dev_b, cpu_asg_dev_ids, expert_down_b, nc, L, s());
    }

    if (trace) {
        const uint64_t hx = trace_hash(pinned_cpu_x, size_t(n) * size_t(L) * 2u);
        const uint64_t ho = trace_hash(pinned_cpu_out, cpu_out_asg.size() * size_t(L) * 2u);
        const uint64_t hr = trace_hash(host_ids.data(), host_ids.size() * sizeof(int));
        std::fprintf(stderr, "NCPT mi=%d n=%d pf=%d r=%016llx x=%016llx o=%016llx hit=%s prom=%s scr=%s cpu=%s aprom=%s\n",
                     mi, n, int(is_prefill), (unsigned long long)hr, (unsigned long long)hx, (unsigned long long)ho,
                     trace_ids(uniq_hit_ids).c_str(), trace_ids(sync_prom).c_str(), trace_ids(tr_scr).c_str(),
                     trace_ids(tr_cpu).c_str(), trace_ids(async_prom).c_str());
    }
    if (!is_prefill && !async_prom.empty() && bank->can_promote_async(mi)) {
        if (!tp && !save_verify) {
            (void)bank->promote_async(mi, async_prom, /*defer_heat=*/false);
        } else {
            const size_t row0_lim = std::min(host_ids.size(), size_t(K));
            for (int pid : async_prom) {
                const bool in_row0 = !save_verify ||
                    (std::find(host_ids.begin(), host_ids.begin() + ptrdiff_t(row0_lim), pid) !=
                     host_ids.begin() + ptrdiff_t(row0_lim));
                pending_async_promotes.push_back({mi, pid, async_gain, save_verify, in_row0});
            }
        }
    }
    return true;
}

void NemoChonkCuda::flush_deferred_async_promotes(bool committed_only, int max_promotes) {
    if (pending_async_promotes.empty()) return;
    std::vector<PendingAsyncPromote> cands;
    if (committed_only) {
        std::vector<PendingAsyncPromote> rem;
        cands.reserve(pending_async_promotes.size());
        rem.reserve(pending_async_promotes.size());
        for (const auto & c : pending_async_promotes) {
            if (c.committed_row0) cands.push_back(c);
            else rem.push_back(c);
        }
        pending_async_promotes = std::move(rem);
    } else {
        cands = std::move(pending_async_promotes);
        pending_async_promotes.clear();
    }
    if (cands.empty() || !bank || unusable) return;

    auto clean_gain = [](float g) { return (std::isfinite(g) && g > 0.0f) ? g : 0.0f; };
    std::stable_sort(cands.begin(), cands.end(), [&](const PendingAsyncPromote & a, const PendingAsyncPromote & b) {
        return clean_gain(a.gain) > clean_gain(b.gain);
    });
    if (max_promotes > 0 && int(cands.size()) > max_promotes) cands.resize(size_t(max_promotes));

    std::vector<MixedExpertCache::AsyncPromoteItem> batch;
    batch.reserve(cands.size());
    for (const auto & c : cands) batch.push_back({c.moe_idx, c.expert_id, c.defer_heat});

    const bool multi_gpu = tp && tp->world() > 1;
    size_t max_bytes = host_tier_peer_async_promote_budget(
        multi_gpu, last_relay_wait_us, pcie_h2d_gbps, 0.0, max_moe_slot_bytes);
    if (max_promotes > 0 && max_moe_slot_bytes > 0) {
        max_bytes = std::min(max_bytes, size_t(max_promotes) * max_moe_slot_bytes);
    }
    (void)bank->promote_async_batch(batch, max_bytes);
}

void NemoChonkCuda::run_moe_routed_experts(const NemoChonkLayer & w, const float * lat_p, int n,
                                           bool is_prefill, bool save_verify, bool overlap_ready, bool full_gpu,
                                           bool skip_det_tick) {
    const int L = cfg.moe_latent_dim, F = cfg.ff_exp_default;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const int mi = w.moe_idx;
    const bool unbanked = (w.float_experts[0].p != nullptr);
    // The CPU lane and the GPU kernels round apart, so residency picks output bits: one deterministic epoch per call.
    if (bank && !skip_det_tick) bank->det_tick();
    const bool use_cpu = !unbanked && !full_gpu && overlap_ready && n <= kNemoChonkCpuSmallMax &&
                         n * K <= HostTierCpuExec::kMaxAssign && bank != nullptr &&
                         cpu_lane_active(mi) && bank->bank_ready(mi);
    const bool lu_h = mat_wants_half(w.latent_up, n);
    const bool track_decode_disk = !is_prefill && host_tier_enabled_in_bank && host_tier;
    const uint64_t disk_before = track_decode_disk
                                     ? (host_tier->stats().loads + host_tier->stats().stream_reads)
                                     : 0u;

    if (unbanked) {
        moe_common::expert_matvec_f32(static_cast<const float *>(w.float_experts[0].p), lat_p, expert_up_f,
                                      F, L, expert_ids, n, K, false, s());
        nemochonk_cuda::clamped_relu_sqr_f32(expert_up_f, expert_act_f, nullptr, n * K * F, cfg.relu_clamp, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(w.float_experts[1].p), expert_act_f, routed_lat_f,
                                      L, F, expert_ids, n, K, true, s());
        nemochonk_cuda::moe_combine_rmsnorm_f32(routed_lat_f, route_weights, w.routed_norm, routed_norm_buf,
                                                lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
    } else if (full_gpu) {
        run_full_bank_experts(mi, n);
        nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                 lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
    } else {
        std::vector<int> host_ids;
        const bool prof_rw = !is_prefill && debug_on("profile");
        const auto t_rw0 = prof_rw ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (overlap_ready) {
            nemochonk_check(cudaEventSynchronize(route_ev.get()), "waiting for shortcut router");
            lot_slots_pending = {false, false};
            host_ids.assign(pinned_experts, pinned_experts + size_t(n) * size_t(K));
        } else {
            common::f32_to_half(lat_p, expert_lat_h, n * L, s());
            host_ids.resize(size_t(n) * size_t(K));
            nemochonk_check(cudaMemcpyAsync(host_ids.data(), expert_ids, host_ids.size() * sizeof(int),
                                            cudaMemcpyDeviceToHost, s()), "reading batch routed IDs");
            synchronize();
            lot_slots_pending = {false, false};
        }
        if (prof_rw) {
            dec_prof.route_wait_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_rw0).count();
        }
        if (save_verify && size_t(mi) < verify_pending.moe_routes.size()) {
            verify_pending.moe_routes[size_t(mi)] = host_ids;
        }

        const bool handled = use_cpu && run_cpu_lane_misses(mi, n, host_ids, save_verify, is_prefill);
        if (!handled && nc_trace_on()) {
            std::vector<int> res;
            for (int id : host_ids) if (bank->bank_ready(mi) && bank->resident(mi, id)) res.push_back(id);
            std::fprintf(stderr, "NCPT mi=%d n=%d pf=%d GPUONLY use_cpu=%d ready=%d res=%s all=%s\n", mi, n, int(is_prefill),
                         int(use_cpu), int(bank->bank_ready(mi)), trace_ids(res).c_str(), trace_ids(host_ids).c_str());
        }
        if (!handled) {
            if (n == 1 && !save_verify) {
                const auto slots = is_prefill
                    ? bank->prepare_prefill_lot(mi, host_ids, 0, host_tier_partial_ram)
                    : bank->prepare(mi, host_ids);
                const auto & missed = bank->last_missed();
                int n_hit = 0, n_miss = 0;
                for (int k = 0; k < K; ++k) (missed[size_t(k)] ? ++n_miss : ++n_hit);
                const Mat u = bank->up(), d = bank->down();
                if (n_hit > 0 && n_miss > 0) {
                    int hi_i = 0, mi_i = n_hit;
                    for (int k = 0; k < K; ++k) {
                        const int dst = missed[size_t(k)] ? mi_i++ : hi_i++;
                        pinned_slots[dst] = slots[size_t(k)];
                        pinned_asg[dst] = k;
                    }
                    nemochonk_check(cudaMemcpyAsync(expert_ids, pinned_slots, size_t(K) * sizeof(int),
                                                    cudaMemcpyHostToDevice, s()), "uploading split slot IDs");
                    nemochonk_check(cudaMemcpyAsync(decode_asg_ids, pinned_asg, size_t(K) * sizeof(int),
                                                    cudaMemcpyHostToDevice, s()), "uploading split asg IDs");
                    project_2mat_experts(u, d, expert_lat_h, expert_ids, 1, n_hit, expert_tmp_b);
                    nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids, expert_down_b, n_hit, L, s());
                    bank->wait_misses();
                    project_2mat_experts(u, d, expert_lat_h, expert_ids + n_hit, 1, n_miss, expert_tmp_b);
                    nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids + n_hit, expert_down_b, n_miss, L, s());
                } else {
                    std::copy_n(slots.data(), K, pinned_slots);
                    nemochonk_check(cudaMemcpyAsync(expert_ids, pinned_slots, size_t(K) * sizeof(int),
                                                    cudaMemcpyHostToDevice, s()), "uploading slot IDs");
                    if (n_miss > 0) bank->wait_misses();
                    project_2mat_experts(u, d, expert_lat_h, expert_ids, 1, K, expert_down_b);
                }
            } else {
                const NemoChonkSlotPlanGuard plan_guard(*bank, mi);
                const int bank_cap = plan_guard.cap;
                const int tier_wave_cap = (host_tier_enabled_in_bank && host_tier)
                    ? std::max(K, host_tier->class_active_blocks(mi) / (host_tier_copy_back ? 2 : 1))
                    : bank_cap;
                int wave_slots = bank_cap;
                if (host_tier_enabled_in_bank && host_tier && (!is_prefill || !host_tier_scan_bypass)) {
                    wave_slots = std::min(wave_slots, tier_wave_cap);
                }

                // Resident-first expert-major prefill partitioning: for n > verify_max when experts exceed bank_cap,
                // run all VRAM-resident assignments across all n tokens in 1 pass (0 misses/evictions), then batch
                // only the remaining cold unique experts (<= E - bank_cap) into <= wave_slots lots so each expert is
                // loaded and scanned at most ONCE per chunk instead of repeatedly across token waves.
                bool did_res_first = false;
                if (is_prefill && n > kNemoChonkVerifyMax && bank_cap < E && moe_slot_counts && moe_slot_groups) {
                    const int total_asg = n * K;
                    std::vector<uint8_t> seen(size_t(E), 0);
                    std::vector<int> res_uniq, cold_uniq;
                    res_uniq.reserve(size_t(E));
                    cold_uniq.reserve(size_t(E));
                    const bool ready = bank->bank_ready(mi);
                    for (int a = 0; a < total_asg; ++a) {
                        const int e = host_ids[size_t(a)];
                        if (e < 0 || e >= E || seen[size_t(e)]) continue;
                        seen[size_t(e)] = 1;
                        if (ready && bank->resident(mi, e)) res_uniq.push_back(e);
                        else cold_uniq.push_back(e);
                    }

                    // Stream cold prefill experts through the ARC-Heat scan window so long prefills do not evict
                    // hot decode experts from VRAM, and keep scan_bypass active whenever host_tier_scan_bypass is set.
                    const int scan_slots = ExpertHeatPolicy::scan_slots_for(bank_cap);
                    const bool protect_vram = ready && scan_slots >= 2;
                    const bool protect_scan = protect_vram || host_tier_scan_bypass;
                    int cold_wave = protect_vram ? std::min(wave_slots, scan_slots) : wave_slots;
                    if (!host_tier_scan_bypass && host_tier_enabled_in_bank && host_tier) {
                        cold_wave = std::min(cold_wave, tier_wave_cap);
                    }

                    // Concurrent CPU-lane prefill: offload the lightest RAM-resident cold experts asynchronously
                    // onto the CPU worker pool while the GPU executes VRAM-resident + heavy cold waves in parallel.
                    struct AsyncCpuPrefillGuard {
                        HostTierCpuExec * exec = nullptr;
                        MixedExpertCache * cache = nullptr;
                        int layer = -1;
                        std::vector<int> ext_blocks;
                        ~AsyncCpuPrefillGuard() {
                            if (exec && exec->async_active()) {
                                try { exec->wait_async(); } catch (...) {}
                            }
                            if (cache && !ext_blocks.empty()) {
                                try { cache->unpin_host_tier_ext(layer, ext_blocks); } catch (...) {}
                            }
                        }
                    } async_cpu_guard;

                    std::vector<int> gpu_cold_uniq = cold_uniq;
                    std::vector<int> cpu_pf_out_asg;
                    const bool res_first_ok = size_t(mi) < moe_res_first_eligible.size() && moe_res_first_eligible[size_t(mi)] != 0;
                    const size_t slot_b = size_t(mi) < moe_slot_bytes.size() ? moe_slot_bytes[size_t(mi)] : 0u;
                    if (res_first_ok && overlap_ready && ready && cpu_lane_active(mi) && !cold_uniq.empty() &&
                        slot_b > 0 && cpu_pf_max_asg > 0 &&
                        pinned_cpu_x && pinned_cpu_out && pinned_cpu_asg && cpu_out_dev_b && cpu_asg_dev_ids) {
                        std::vector<std::vector<int>> buckets(static_cast<size_t>(E));
                        std::vector<uint8_t> res_mask(static_cast<size_t>(E), 0u);
                        std::vector<uint8_t> in_tier_mask(static_cast<size_t>(E), 0u);
                        for (int a = 0; a < total_asg; ++a) {
                            const int e = host_ids[size_t(a)];
                            if (e >= 0 && e < E) buckets[size_t(e)].push_back(a);
                        }
                        for (int e : res_uniq) {
                            if (e >= 0 && e < E) res_mask[size_t(e)] = 1u;
                        }
                        for (int e : cold_uniq) {
                            if (e >= 0 && e < E && host_tier->peek(mi, e) >= 0) in_tier_mask[size_t(e)] = 1u;
                        }
                        const double pcie_gbps = pcie_h2d_gbps > 0.0 ? pcie_h2d_gbps : 12.0;
                        double nvme_gbps = 4.0;
                        {
                            const auto st = host_tier->stats();
                            const uint64_t disk_b = st.load_bytes + st.stream_read_bytes;
                            if (disk_b >= (uint64_t(256) << 20) && st.load_ms > 1.0)
                                nvme_gbps = std::clamp(double(disk_b) / (st.load_ms * 1.0e6), 1.0, 16.0);
                        }
                        const HostTierCpuTiming * cpu_cost =
                            (size_t(mi) < moe_cpu_cost.size() && moe_cpu_cost[size_t(mi)].valid())
                                ? &moe_cpu_cost[size_t(mi)]
                                : nullptr;
                        const int max_cpu_asgs = int(std::min<size_t>(cpu_pf_max_asg, size_t(std::numeric_limits<int>::max())));
                        std::vector<int> cpu_cand = host_tier_select_prefill_cpu_experts(
                            buckets, res_mask, in_tier_mask, slot_b, cpu_exec->threads(), pcie_gbps, nvme_gbps,
                            /*max_tok_per_expert=*/0, max_cpu_asgs, cpu_cost, /*exclude_mask=*/nullptr, host_ddr_gbps);
                        const int active_blocks = host_tier->class_active_blocks(mi);
                        const int pin_budget = std::max(0, active_blocks - std::max(cold_wave, K));
                        if (int(cpu_cand.size()) > pin_budget) cpu_cand.resize(size_t(pin_budget));
                        if (!cpu_cand.empty()) {
                            std::vector<const char *> cpu_ptrs;
                            async_cpu_guard.cache = bank.get();
                            async_cpu_guard.layer = mi;
                            bank->pin_host_tier_ram_hits_ext(mi, cpu_cand, cpu_ptrs, async_cpu_guard.ext_blocks);

                            size_t planned_asg = 0;
                            for (size_t i = 0; i < cpu_cand.size(); ++i) {
                                if (i < cpu_ptrs.size() && cpu_ptrs[i]) planned_asg += buckets[size_t(cpu_cand[i])].size();
                            }
                            std::vector<uint8_t> on_cpu(size_t(E), 0);
                            std::vector<HostTierCpuAssignment> cpu_asgs;
                            cpu_asgs.reserve(planned_asg);
                            cpu_pf_out_asg.reserve(planned_asg);
                            for (size_t i = 0; i < cpu_cand.size(); ++i) {
                                if (i >= cpu_ptrs.size() || !cpu_ptrs[i]) continue;
                                const int e = cpu_cand[i];
                                on_cpu[size_t(e)] = 1;
                                for (int a : buckets[size_t(e)]) {
                                    cpu_asgs.push_back({a / K, int(cpu_asgs.size()), e, cpu_ptrs[i]});
                                    cpu_pf_out_asg.push_back(a);
                                }
                            }
                            if (!cpu_asgs.empty()) {
                                gpu_cold_uniq.clear();
                                gpu_cold_uniq.reserve(cold_uniq.size());
                                for (int e : cold_uniq) {
                                    if (!on_cpu[size_t(e)]) gpu_cold_uniq.push_back(e);
                                }
                                if (cpu_out_pending && cpu_out_ev) {
                                    nemochonk_check(cudaEventSynchronize(cpu_out_ev.get()),
                                                    "waiting for prior CPU-lane output upload");
                                    cpu_out_pending = false;
                                }
                                async_cpu_guard.exec = cpu_exec.get();
                                cpu_exec->start_async_f16(moe_cpu_desc[size_t(mi)],
                                                          reinterpret_cast<const uint16_t *>(pinned_cpu_x), n,
                                                          std::move(cpu_asgs), pinned_cpu_out);
                            }
                        }
                    }

                    if (nc_trace_on()) {
                        std::vector<int> pf_cpu;
                        for (int e : cold_uniq)
                            if (std::find(gpu_cold_uniq.begin(), gpu_cold_uniq.end(), e) == gpu_cold_uniq.end()) pf_cpu.push_back(e);
                        std::fprintf(stderr, "NCPF mi=%d n=%d res=%s gpucold=%s cpu=%s\n", mi, n, trace_ids(res_uniq).c_str(),
                                     trace_ids(gpu_cold_uniq).c_str(), trace_ids(pf_cpu).c_str());
                    }
                    // Double-buffered pinned_slots upload + host per-slot tally (eliminates empty GEMM CTAs).
                    std::vector<int> lot_h_counts;
                    auto upload_lot_slots = [&](const std::vector<int> & slot_of, int n_slots) {
                        const int buf = lot_slots_buf;
                        lot_slots_buf ^= 1;
                        if (lot_slots_pending[size_t(buf)] && lot_slots_ev[size_t(buf)]) {
                            nemochonk_check(cudaEventSynchronize(lot_slots_ev[size_t(buf)].get()),
                                            "waiting for prior prefill slot upload");
                            lot_slots_pending[size_t(buf)] = false;
                        }
                        lot_h_counts.assign(size_t(n_slots), 0);
                        int * ps = pinned_slots + size_t(buf) * size_t(chunk) * size_t(K);
                        for (int a = 0; a < total_asg; ++a) {
                            const int sl = slot_of[size_t(host_ids[size_t(a)])];
                            ps[a] = sl;
                            if (sl >= 0 && sl < n_slots) ++lot_h_counts[size_t(sl)];
                        }
                        nemochonk_check(cudaMemcpyAsync(expert_ids, ps, size_t(total_asg) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()), "uploading prefill lot slot IDs");
                        if (lot_slots_ev[size_t(buf)]) {
                            nemochonk_check(cudaEventRecord(lot_slots_ev[size_t(buf)].get(), s()),
                                            "recording prefill slot upload event");
                            lot_slots_pending[size_t(buf)] = true;
                        }
                    };

                    // Partition remaining GPU cold experts: RAM-resident ones stream via double-buffered transient
                    // scratch (overlapping H2D with GEMM, 0 VRAM bank evictions); disk misses use bank lots.
                    std::vector<int> scr_cold_ids, lot_cold_ids;
                    std::vector<const char *> scr_cold_ptrs;
                    const int scr_slots = (res_first_ok && ready && host_tier_enabled_in_bank && host_tier)
                                              ? bank->transient_scratch_slots()
                                              : 0;
                    const int scr_half = scr_slots / 2;
                    if (scr_half > 0 && !gpu_cold_uniq.empty()) {
                        const int active_blocks = host_tier->class_active_blocks(mi);
                        const int rem_pin = std::max(0, active_blocks - int(async_cpu_guard.ext_blocks.size()) - std::max(cold_wave, K));
                        const size_t n_try = std::min(gpu_cold_uniq.size(), size_t(rem_pin));
                        if (n_try > 0) {
                            std::vector<int> try_ids(gpu_cold_uniq.begin(), gpu_cold_uniq.begin() + ptrdiff_t(n_try));
                            std::vector<const char *> try_ptrs;
                            std::vector<int> scr_ext;
                            async_cpu_guard.cache = bank.get();
                            async_cpu_guard.layer = mi;
                            async_cpu_guard.ext_blocks.reserve(async_cpu_guard.ext_blocks.size() + n_try);
                            bank->pin_host_tier_ram_hits_ext(mi, try_ids, try_ptrs, scr_ext);
                            async_cpu_guard.ext_blocks.insert(async_cpu_guard.ext_blocks.end(), scr_ext.begin(), scr_ext.end());
                            scr_cold_ids.reserve(n_try);
                            scr_cold_ptrs.reserve(n_try);
                            lot_cold_ids.reserve(gpu_cold_uniq.size());
                            for (size_t i = 0; i < n_try; ++i) {
                                if (i < try_ptrs.size() && try_ptrs[i]) {
                                    scr_cold_ids.push_back(try_ids[i]);
                                    scr_cold_ptrs.push_back(try_ptrs[i]);
                                } else {
                                    lot_cold_ids.push_back(try_ids[i]);
                                }
                            }
                            for (size_t i = n_try; i < gpu_cold_uniq.size(); ++i) lot_cold_ids.push_back(gpu_cold_uniq[i]);
                        } else {
                            lot_cold_ids = gpu_cold_uniq;
                        }
                    } else {
                        lot_cold_ids = gpu_cold_uniq;
                    }

                    auto stage_scr_wave = [&](size_t wi, int grp) -> MixedExpertCache::TransientScratchBatch {
                        const size_t beg = wi * size_t(scr_half);
                        const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
                        std::vector<int> we(scr_cold_ids.begin() + ptrdiff_t(beg), scr_cold_ids.begin() + ptrdiff_t(beg + cnt));
                        std::vector<const char *> wp(scr_cold_ptrs.begin() + ptrdiff_t(beg), scr_cold_ptrs.begin() + ptrdiff_t(beg + cnt));
                        return bank->stage_transient_scratch(mi, we, wp, grp);
                    };

                    auto run_expert_lot = [&](const std::vector<int> & lot_experts, bool protect) -> bool {
                        if (lot_experts.empty()) return true;
                        const auto lot_slots = bank->prepare_prefill_lot(mi, lot_experts, 0, protect);
                        bank->wait_misses();
                        const Mat u = bank->up(), d = bank->down();
                        if (!expert_gemm_eligible(u.type, u.fmt) || !expert_gemm_eligible(d.type, d.fmt)) return false;
                        std::vector<int> slot_of(size_t(E), -1);
                        for (size_t i = 0; i < lot_experts.size(); ++i) slot_of[size_t(lot_experts[i])] = lot_slots[i];
                        upload_lot_slots(slot_of, bank_cap);
                        project_2mat_experts_gemm(u, d, expert_lat_h, expert_ids, n, K, bank_cap, expert_down_b,
                                                  lot_h_counts.data());
                        return true;
                    };

                    did_res_first = true;
                    const size_t n_scr_waves = scr_cold_ids.empty() ? 0u : (scr_cold_ids.size() + size_t(scr_half) - 1u) / size_t(scr_half);
                    MixedExpertCache::TransientScratchBatch cur_scr{};
                    TransientScratchGuard scr_guard{bank.get()};
                    if (n_scr_waves > 0) {
                        cur_scr = stage_scr_wave(0, 0);
                        scr_guard.mark_staged(0);
                    }

                    if (!res_uniq.empty()) {
                        if (!run_expert_lot(res_uniq, false)) did_res_first = false;
                    }
                    if (did_res_first && n_scr_waves > 0) {
                        for (size_t wi = 0; wi < n_scr_waves; ++wi) {
                            const int grp = int(wi & 1u);
                            MixedExpertCache::TransientScratchBatch next_scr{};
                            if (wi + 1u < n_scr_waves) {
                                const int next_grp = int((wi + 1u) & 1u);
                                next_scr = stage_scr_wave(wi + 1u, next_grp);
                                scr_guard.mark_staged(next_grp);
                            }
                            const size_t beg = wi * size_t(scr_half);
                            const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
                            std::vector<int> slot_of(size_t(E), -1);
                            for (size_t i = 0; i < cnt; ++i) slot_of[size_t(scr_cold_ids[beg + i])] = cur_scr.slot_base + int(i);
                            bank->wait_transient_scratch(grp);
                            upload_lot_slots(slot_of, scr_slots);
                            project_2mat_experts_gemm(cur_scr.up, cur_scr.down, expert_lat_h, expert_ids,
                                                      n, K, scr_slots, expert_down_b, lot_h_counts.data());
                            scr_guard.release(grp);
                            if (wi + 1u < n_scr_waves) cur_scr = next_scr;
                        }
                    } else if (n_scr_waves > 0) {
                        scr_guard.release_all();
                    }
                    const int rem_blocks = host_tier_enabled_in_bank && host_tier
                        ? std::max(0, host_tier->class_active_blocks(mi) - int(async_cpu_guard.ext_blocks.size()))
                        : cold_wave;
                    const int avail_blocks = (host_tier_enabled_in_bank && host_tier)
                        ? std::max(1, rem_blocks / ((!host_tier_scan_bypass && host_tier_copy_back) ? 2 : 1))
                        : cold_wave;
                    int eff_cold_wave = std::max(1, std::min(cold_wave, avail_blocks));
                    if (host_tier_scan_bypass) eff_cold_wave = std::min(eff_cold_wave, 8);
                    for (size_t off = 0; did_res_first && off < lot_cold_ids.size(); off += size_t(eff_cold_wave)) {
                        const size_t cnt = std::min(size_t(eff_cold_wave), lot_cold_ids.size() - off);
                        std::vector<int> batch(lot_cold_ids.begin() + ptrdiff_t(off),
                                               lot_cold_ids.begin() + ptrdiff_t(off + cnt));
                        if (!run_expert_lot(batch, protect_scan)) did_res_first = false;
                    }
                    if (!cpu_pf_out_asg.empty()) {
                        cpu_exec->wait_async();
                        if (did_res_first) {
                            const int nc = int(cpu_pf_out_asg.size());
                            std::copy_n(cpu_pf_out_asg.data(), nc, pinned_cpu_asg);
                            nemochonk_check(cudaMemcpyAsync(cpu_out_dev_b, pinned_cpu_out,
                                                            size_t(nc) * size_t(L) * sizeof(__nv_bfloat16),
                                                            cudaMemcpyHostToDevice, s()), "uploading CPU prefill outputs");
                            nemochonk_check(cudaMemcpyAsync(cpu_asg_dev_ids, pinned_cpu_asg, size_t(nc) * sizeof(int),
                                                            cudaMemcpyHostToDevice, s()), "uploading CPU prefill asg IDs");
                            if (cpu_out_ev) {
                                nemochonk_check(cudaEventRecord(cpu_out_ev.get(), s()), "recording CPU prefill upload event");
                                cpu_out_pending = true;
                            }
                            nemochonk_cuda::scatter_rows_bf16(cpu_out_dev_b, cpu_asg_dev_ids, expert_down_b, nc, L, s());
                        }
                    }
                }

                if (!did_res_first) {
                    const auto waves = stacked_expert_waves(host_ids, K, wave_slots);
                    for (size_t wi = 0; wi < waves.size(); ++wi) {
                        const auto & wave = waves[wi];
                        const int first = wave.first;
                        const int count = wave.tokens;
                        const std::vector<int> slice(host_ids.begin() + ptrdiff_t(first * K),
                                                     host_ids.begin() + ptrdiff_t((first + count) * K));
                        const auto slots = is_prefill
                            ? bank->prepare_prefill_lot(mi, slice, 0, host_tier_partial_ram)
                            : (save_verify ? bank->prepare_verify(mi, slice, count, /*defer_heat=*/true)
                                           : bank->prepare(mi, slice));
                        bank->wait_misses();
                        if (wi > 0) synchronize();
                        const Mat u = bank->up(), d = bank->down();
                        const __half * wave_xh = expert_lat_h + size_t(first) * size_t(L);
                        __nv_bfloat16 * wave_out = expert_down_b + size_t(first) * size_t(K) * size_t(L);

                        if (count >= 2 && count <= kNemoChonkVerifyMax && u.fmt && d.fmt &&
                            u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup()) {
                            std::vector<int> wave_asg(size_t(count) * size_t(K));
                            for (size_t i = 0; i < wave_asg.size(); ++i) wave_asg[i] = int(i);
                            project_2mat_experts_dedup(u, d, wave_xh, slots, wave_asg, K,
                                                       pinned_dmap_gu, pinned_dmap_dn, pinned_slots, pinned_asg, wave_out);
                        } else {
                            int * wave_ids = expert_ids + first * K;
                            std::copy_n(slots.data(), slots.size(), pinned_slots);
                            nemochonk_check(cudaMemcpyAsync(wave_ids, pinned_slots, slots.size() * sizeof(int),
                                                            cudaMemcpyHostToDevice, s()), "uploading wave slot IDs");
                            if (count > kNemoChonkVerifyMax) {
                                std::vector<int> wave_counts(size_t(bank_cap), 0);
                                for (int sl : slots) {
                                    if (sl >= 0 && sl < bank_cap) ++wave_counts[size_t(sl)];
                                }
                                project_2mat_experts_gemm(u, d, wave_xh, wave_ids, count, K, bank_cap, wave_out,
                                                          wave_counts.data());
                            } else {
                                project_2mat_experts(u, d, wave_xh, wave_ids, count, K, wave_out);
                            }
                        }
                    }
                }
            }
        }

        nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                 lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
    }
    if (track_decode_disk) {
        const auto & st = host_tier->stats();
        const uint64_t disk_after = st.loads + st.stream_reads;
        if (disk_after > disk_before) {
            const uint64_t d = disk_after - disk_before;
            decode_disk_misses += d;
            decode_disk_misses_total += d;
        }
    }
    project(w.latent_up, routed_norm_buf, lu_h ? input_half : nullptr, routed_out_buf, n);
}

// Unified Shortcut-MoE block (decode n == 1, verify n = 2..8, and chunked prefill n = 1..1024).
void NemoChonkCuda::run_block_moe(const NemoChonkLayer & w, int pos, int n, bool is_prefill, bool save_verify,
                                  const int * d_pos, const NemoChonkDsaGraphPlan * dsa_plan, bool assume_full_gpu) {
    const int H = cfg.hidden, L = cfg.moe_latent_dim;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const int mi = w.moe_idx;
    const bool unbanked = !assume_full_gpu && (w.float_experts[0].p != nullptr);
    const bool overlap_ready = assume_full_gpu || (!unbanked && bank != nullptr);
    const bool full_gpu = assume_full_gpu || (overlap_ready && try_activate_full_bank(mi));
    const bool use_cpu = overlap_ready && !full_gpu && cpu_lane_active(mi) && bank->bank_ready(mi) &&
                         (n <= kNemoChonkCpuSmallMax || (is_prefill && bank->slots(mi) < E));

    // 1. Pre-mixer shortcut readout + router + latent_down (MUST read streams_buf before mixer writes it!)
    const bool trace_blk = nc_trace_on();
    const bool sc_h = w.moe_pre_fused.p ? mat_wants_half(w.moe_pre_fused, n)
                                        : (mat_wants_half(w.router, n) || mat_wants_half(w.latent_down, n));
    const bool attn_h = mixer_wants_half(w, n);
    const bool used_dual_read = !is_prefill && !trace_blk && n <= kNemoChonkVerifyMax && mixer_in_half &&
                                w.ffn_pre_exp_norm && w.attn_norm;

    const bool lu_stream_safe = (!w.latent_up.fmt && n <= 8) ||
                                (w.latent_up.fmt && mat_wants_half(w.latent_up, n));
    const bool x3_routed = (w.latent_up.type == GGML_X3) ||
                           (full_gpu && bank && bank->bank_ready(mi) &&
                            (bank->bank_mat(mi, 1).type == GGML_X3 || bank->bank_mat(mi, 2).type == GGML_X3));
    const bool use_dual = dual_stream_moe && full_gpu && !unbanked && !is_prefill && !trace_blk && !x3_routed &&
                          n <= kNemoChonkVerifyMax && moe_stream && moe_fork_ev && moe_join_ev &&
                          expert_up_dec_b && expert_act_dec_h && expert_lu_half && lu_stream_safe;

    auto mat_stream_safe = [&](const Mat & m) -> bool {
        if (!m.fmt) return n <= 8;
        return m.type != GGML_X3 && !m.fmt->has_a8() && mat_wants_half(m, n);
    };
    const bool pre_stream_safe = w.moe_pre_fused.p
        ? mat_stream_safe(w.moe_pre_fused)
        : (mat_stream_safe(w.router) && mat_stream_safe(w.latent_down));
    const bool early_dual_fork = used_dual_read && use_dual && pre_stream_safe && moe_sc_half && overlap_ready;

    if (used_dual_read) {
        nemochonk_cuda::hc_read_rmsnorm_dual(
            streams_buf,
            w.hc_moe_read, w.ffn_pre_exp_norm, shortcut_buf,
            sc_h ? (early_dual_fork ? moe_sc_half : input_half) : nullptr,
            w.hc_attn_read, w.attn_norm, x_buf, attn_h ? mixer_in_half : nullptr,
            H, cfg.rms_eps, n, s());
    } else {
        nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_moe_read, w.ffn_pre_exp_norm, shortcut_buf,
                                        sc_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
    }

    struct DualJoinGuard {
        cudaStream_t main_s = nullptr;
        cudaStream_t side_s = nullptr;
        cudaEvent_t ev = nullptr;
        bool pending = false;
        void join() {
            if (!pending) return;
            pending = false;
            nemochonk_check(cudaEventRecord(ev, side_s), "recording MoE join CUDA event");
            nemochonk_check(cudaStreamWaitEvent(main_s, ev, 0), "waiting for MoE side stream");
        }
        ~DualJoinGuard() noexcept {
            if (!pending) return;
            pending = false;
            (void)cudaEventRecord(ev, side_s);
            (void)cudaStreamWaitEvent(main_s, ev, 0);
        }
    } dual_join{s(), moe_stream.get(), moe_join_ev.get(), false};

    const float * rl_p = route_logits;
    const float * lat_p = lat_buf;
    if (early_dual_fork) {
        cudaStream_t ms = moe_stream.get();
        if (bank && !assume_full_gpu) bank->det_tick();
        nemochonk_check(cudaEventRecord(moe_fork_ev.get(), s()), "recording early MoE fork CUDA event");
        nemochonk_check(cudaStreamWaitEvent(ms, moe_fork_ev.get(), 0), "forking early MoE side stream");
        dual_join.pending = true;
        auto proj_side = [&](const Mat & m, const float * f32_in, const __half * h_in, float * out) {
            if (!m.fmt) {
                common::mv_f32(static_cast<const float *>(m.p), f32_in, out, m.rows, m.cols, n, ms);
            } else {
                m.fmt->matvec_f32(m, h_in, out, n, ms);
            }
        };
        const __half * sch = sc_h ? moe_sc_half : nullptr;
        if (w.moe_pre_fused.p) {
            proj_side(w.moe_pre_fused, shortcut_buf, sch, moe_pre_out);
            if (n == 1) {
                rl_p = moe_pre_out;
                lat_p = moe_pre_out + E;
            } else {
                nemochonk_cuda::split_2_f32(moe_pre_out, route_logits, E, lat_buf, L, n, ms);
            }
        } else {
            proj_side(w.router, shortcut_buf, sch, route_logits);
            proj_side(w.latent_down, shortcut_buf, sch, lat_buf);
        }
        moe_common::route_sigmoid_topk(rl_p, w.router_bias, expert_ids, route_weights, E, K,
                                       cfg.expert_weights_norm, cfg.routed_scale, cfg.router_bias_on_logits, n, ms);
        common::f32_to_half(lat_p, expert_lat_h, n * L, ms);
        run_full_bank_experts(mi, n, ms, expert_up_dec_b, expert_act_dec_h);
        const bool lu_h = (w.latent_up.fmt != nullptr);
        nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                 lu_h ? expert_lu_half : nullptr, K, L, cfg.rms_eps, n, ms);
        if (!w.latent_up.fmt) {
            common::mv_f32(static_cast<const float *>(w.latent_up.p), routed_norm_buf, routed_out_buf,
                           w.latent_up.rows, w.latent_up.cols, n, ms);
        } else {
            w.latent_up.fmt->matvec_f32(w.latent_up, expert_lu_half, routed_out_buf, n, ms);
        }
    } else {
        if (w.moe_pre_fused.p) {
            project(w.moe_pre_fused, shortcut_buf, sc_h ? input_half : nullptr, moe_pre_out, n);
            if (n == 1) {
                rl_p = moe_pre_out;
                lat_p = moe_pre_out + E;
            } else {
                nemochonk_cuda::split_2_f32(moe_pre_out, route_logits, E, lat_buf, L, n, s());
            }
        } else {
            project(w.router, shortcut_buf, sc_h ? input_half : nullptr, route_logits, n);
            project(w.latent_down, shortcut_buf, sc_h ? input_half : nullptr, lat_buf, n);
        }
        moe_common::route_sigmoid_topk(rl_p, w.router_bias, expert_ids, route_weights, E, K,
                                       cfg.expert_weights_norm, cfg.routed_scale, cfg.router_bias_on_logits, n, s());

        if (overlap_ready) {
            common::f32_to_half(lat_p, expert_lat_h, n * L, s());
            if (!full_gpu) {
                // Overlap D2H of routed IDs (+ latent inputs for CPU lane) behind Mixer + Shared Expert!
                nemochonk_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(n) * size_t(K) * sizeof(int),
                                                cudaMemcpyDeviceToHost, s()), "reading routed IDs");
                if (use_cpu && pinned_cpu_x) {
                    nemochonk_check(cudaMemcpyAsync(pinned_cpu_x, expert_lat_h, size_t(n) * size_t(L) * sizeof(__half),
                                                    cudaMemcpyDeviceToHost, s()), "reading latent inputs");
                }
                nemochonk_check(cudaEventRecord(route_ev.get(), s()), "recording shortcut route event");
                if (!is_prefill) (void)cudaStreamQuery(s());
            }
        }

        if (use_dual) {
            if (bank && !assume_full_gpu) bank->det_tick();
            nemochonk_check(cudaEventRecord(moe_fork_ev.get(), s()), "recording MoE fork CUDA event");
            nemochonk_check(cudaStreamWaitEvent(moe_stream.get(), moe_fork_ev.get(), 0), "forking MoE side stream");
            dual_join.pending = true;
            run_full_bank_experts(mi, n, moe_stream.get(), expert_up_dec_b, expert_act_dec_h);
            const bool lu_h = (w.latent_up.fmt != nullptr);
            nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                     lu_h ? expert_lu_half : nullptr, K, L, cfg.rms_eps, n, moe_stream.get());
            if (!w.latent_up.fmt) {
                common::mv_f32(static_cast<const float *>(w.latent_up.p), routed_norm_buf, routed_out_buf,
                               w.latent_up.rows, w.latent_up.cols, n, moe_stream.get());
            } else {
                w.latent_up.fmt->matvec_f32(w.latent_up, expert_lu_half, routed_out_buf, n, moe_stream.get());
            }
        }
    }

    const size_t tr_off = size_t(n - 1) * size_t(cfg.hc_mult) * size_t(H);  // last token's streams
    auto dev_hash = [&](const float * p, size_t count) -> unsigned long long {
        std::vector<float> h(count);
        nemochonk_check(cudaMemcpyAsync(h.data(), p, count * 4u, cudaMemcpyDeviceToHost, s()), "trace");
        synchronize();
        return (unsigned long long)trace_hash(h.data(), count * 4u);
    };
    const unsigned long long h_pre = trace_blk ? dev_hash(streams_buf + tr_off, size_t(cfg.hc_mult) * size_t(H)) : 0ull;
    // 2. Enqueue Mixer + residual write + Shared Expert on main GPU stream IMMEDIATELY
    const bool fuse_post_mixer = (cfg.n_expert_shared > 0 && !trace_blk);
    run_mixer(w, pos, n, save_verify, d_pos, dsa_plan,
              /*pre_normed=*/used_dual_read, /*pre_attn_h=*/attn_h ? mixer_in_half : nullptr,
              /*skip_hc_write=*/fuse_post_mixer);
    const unsigned long long h_mix = trace_blk ? dev_hash(streams_buf + tr_off, size_t(cfg.hc_mult) * size_t(H)) : 0ull;
    if (cfg.n_expert_shared > 0) {
        const bool sh_h = mat_wants_half(w.shared_up, n);
        if (fuse_post_mixer) {
            nemochonk_cuda::hc_write_and_read_rmsnorm(
                streams_buf, y_buf, w.hc_attn_mix, w.hc_attn_write,
                w.hc_ffn_read, w.ffn_norm, x_buf, sh_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
        } else {
            nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                            sh_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
        }
        run_2mat_ffn(w.shared_up, w.shared_down, shared_buf, n, sh_h ? input_half : nullptr);
    }
    if (trace_blk) {
        std::fprintf(stderr, "NCPB mi=%d gdp=%d pos=%d n=%d pre=%016llx mix=%016llx\n", mi, int(w.is_gdp), pos, n, h_pre, h_mix);
    }

    // 3. Routed experts -> combine + RMSNorm -> latent_up
    if (use_dual) {
        dual_join.join();
    } else {
        run_moe_routed_experts(w, lat_p, n, is_prefill, save_verify, overlap_ready, full_gpu, assume_full_gpu);
    }

    // 4. shared + routed -> residual write
    if (cfg.n_expert_shared > 0 && !trace_blk) {
        nemochonk_cuda::hc_write_inplace_add2(streams_buf, shared_buf, routed_out_buf,
                                             w.hc_ffn_mix, w.hc_ffn_write, H, n, s());
    } else {
        float * ffn_total = routed_out_buf;
        if (cfg.n_expert_shared > 0) {
            common::add(shared_buf, routed_out_buf, n * H, s());
            ffn_total = shared_buf;
        }
        nemochonk_cuda::hc_write_inplace(streams_buf, ffn_total, w.hc_ffn_mix, w.hc_ffn_write, H, n, s());
    }
    if (n == 1 && !is_prefill && nc_trace_on()) {
        std::vector<uint16_t> db(size_t(K) * size_t(L));
        std::vector<float> st(size_t(cfg.hc_mult) * size_t(H));
        std::vector<float> ro(static_cast<size_t>(H));
        nemochonk_check(cudaMemcpyAsync(db.data(), expert_down_b, db.size() * 2u, cudaMemcpyDeviceToHost, s()), "trace");
        nemochonk_check(cudaMemcpyAsync(ro.data(), routed_out_buf, ro.size() * 4u, cudaMemcpyDeviceToHost, s()), "trace");
        nemochonk_check(cudaMemcpyAsync(st.data(), streams_buf, st.size() * 4u, cudaMemcpyDeviceToHost, s()), "trace");
        synchronize();
        std::string per;
        for (int k = 0; k < K; ++k) {
            char b[8];
            std::snprintf(b, sizeof(b), "%04x,", unsigned(trace_hash(db.data() + size_t(k) * size_t(L), size_t(L) * 2u) & 0xffffu));
            per += b;
        }
        std::fprintf(stderr, "NCPD mi=%d down=%s routed=%016llx streams=%016llx\n", w.moe_idx, per.c_str(),
                     (unsigned long long)trace_hash(ro.data(), ro.size() * 4u),
                     (unsigned long long)trace_hash(st.data(), st.size() * 4u));
    }
}

void NemoChonkCuda::enable_dual_stream_moe() {
    const NemoChonkScopedDevice dev_guard(owner_dev);
    dual_stream_moe = true;
    if (!moe_stream) {
        cudaStream_t moes = nullptr;
        nemochonk_check(cudaStreamCreateWithFlags(&moes, cudaStreamNonBlocking), "creating MoE CUDA stream");
        moe_stream.reset(moes);
    }
    if (!moe_fork_ev) {
        cudaEvent_t mfe = nullptr;
        nemochonk_check(cudaEventCreateWithFlags(&mfe, cudaEventDisableTiming), "creating MoE fork CUDA event");
        moe_fork_ev.reset(mfe);
    }
    if (!moe_join_ev) {
        cudaEvent_t mje = nullptr;
        nemochonk_check(cudaEventCreateWithFlags(&mje, cudaEventDisableTiming), "creating MoE join CUDA event");
        moe_join_ev.reset(mje);
    }
    if (n_local_moe > 0 && !expert_up_dec_b) {
        const size_t F_exp = size_t(std::max(1, cfg.ff_exp_default));
        const size_t L = size_t(cfg.moe_latent_dim);
        const size_t K = size_t(cfg.n_expert_used);
        expert_up_dec_b = alloc<__nv_bfloat16>(size_t(kNemoChonkVerifyMax) * K * F_exp);
        expert_act_dec_h = reinterpret_cast<__half *>(expert_up_dec_b);
        expert_lu_half = alloc<__half>(size_t(kNemoChonkVerifyMax) * L);
    }
}

void NemoChonkCuda::allocate_decode_scratch() {
    if (!mixer_in_half) mixer_in_half = alloc<__half>(size_t(kNemoChonkVerifyMax) * size_t(cfg.hidden));
    if (!moe_sc_half) moe_sc_half = alloc<__half>(size_t(kNemoChonkVerifyMax) * size_t(cfg.hidden));
    if (!argmax_scratch_v) argmax_scratch_v = alloc<float>(size_t(kNemoChonkVerifyMax) * size_t(common::kArgmax2PassBlocks));
    if (!argmax_scratch_i) argmax_scratch_i = alloc<int>(size_t(kNemoChonkVerifyMax) * size_t(common::kArgmax2PassBlocks));
    nemochonk_cuda::ensure_top1_prob_scratch();
}

void NemoChonkCuda::prepare_verify_head(const GgufFile & g, size_t keep_free) {
    const char * env = std::getenv("TQFN_VERIFY_HEAD");
    if (env && std::string_view(env) == "0") return;
    if (hi != cfg.n_layer || !tqllm::has_mma_m16n8() || !head.p || !head.aux || !head.fmt) return;
    const std::string_view hname(head.fmt->name());
    const bool is_k6 = (head.fmt->u4h_id() == 7 || hname == "K6T");
    const bool is_q8 = (head.fmt->u4h_id() == 18 || hname == "Q8ET");
    if (!is_k6 && !is_q8) return;
    const int V = cfg.vocab, H = cfg.hidden;
    if (V < 64 || head.rows != V || head.cols != H || (H % 256) != 0) return;

    const std::string tname = nemochonk_tensor_name(cfg, -1, NemoChonkRole::Output);
    const auto it = g.tensors.find(tname);
    if (it == g.tensors.end()) return;
    const GgufTensor & t = it->second;
    const size_t qrow = is_k6 ? (size_t(H / 256) * 210u) : (size_t(H / 32) * 34u);
    const uint32_t expect_gguf_type = is_k6 ? uint32_t(GGML_Q6_K) : uint32_t(GGML_Q8_0);
    if (t.type != expect_gguf_type || t.bytes != size_t(V) * qrow) return;

    const int alloc_rows = ((V + 15) / 16) * 16;
    const size_t wbytes = size_t(alloc_rows) * size_t(H / 256) * 96u;
    const size_t abytes = size_t(alloc_rows) * size_t(H / 256) * 20u;
    const size_t scr_bytes = tqllm_cuda::u4h_topk16_scratch_bytes(kNemoChonkVerifyMax);
    const size_t vh_bytes = wbytes + abytes + scr_bytes;
    size_t local_exp_bytes = 0, lazy_vram_reserve = 0, lazy_idx_unmapped_b = 0, n_banked = 0;
    auto add_exp = [&](const std::string & up_n, const std::string & dn_n) {
        const auto iu = g.tensors.find(up_n);
        const auto id = g.tensors.find(dn_n);
        if (iu == g.tensors.end() || id == g.tensors.end()) return;
        const size_t sb = size_t(nemochonk_bank_proj_slot_bytes(iu->second, cfg.n_expert)) +
                          size_t(nemochonk_bank_proj_slot_bytes(id->second, cfg.n_expert));
        if (sb > 0) {
            local_exp_bytes += sb * size_t(cfg.n_expert);
            ++n_banked;
        }
    };
    for (int blk = lo; blk < hi; ++blk) {
        if (local[size_t(blk - lo)].has_moe) {
            add_exp(nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnUpExps),
                    nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnDownExps));
        }
    }
    if (mtp.loaded && mtp.layer.has_moe) {
        add_exp(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps),
                nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps));
    }
    if (!gdp_states.empty()) lazy_vram_reserve += gdp_states.size() * gdp_verify_snapshot_bytes_per_layer(cfg);
    if (!attn_caches.empty() && capacity > uint32_t(cfg.idx_top_k)) {
        const size_t max_idx_rows = size_t(std::min(chunk, kNemoChonkIdxChunk));
        const uint32_t init_r = (dsa_kv.lazy() || dsa_ik_kv.lazy()) ? std::min<uint32_t>(capacity, uint32_t(kNemoChonkLazyKvInitRows)) : capacity;
        lazy_vram_reserve += max_idx_rows * size_t(init_r) * sizeof(float);
        if (capacity > init_r) lazy_idx_unmapped_b = max_idx_rows * size_t(capacity - init_r) * sizeof(float);
    }
    const size_t lazy_kv_unmapped_b =
        (dsa_kv.full_bytes() - dsa_kv.mapped_bytes()) + (dsa_ik_kv.full_bytes() - dsa_ik_kv.mapped_bytes()) + lazy_idx_unmapped_b;
    size_t avail_vram = device_free_bytes();
    if (vram_cap_bytes > 0) {
        const size_t used_now = current_process_vram_bytes();
        avail_vram = std::min(avail_vram, vram_cap_bytes > used_now ? (vram_cap_bytes - used_now) : 0u);
    }
    if (avail_vram < local_exp_bytes + n_banked * kExpertBankMaxPadding + lazy_vram_reserve +
                         lazy_kv_unmapped_b + vh_bytes + keep_free + (size_t(512) << 20)) {
        return;
    }

    uint8_t * w3 = alloc<uint8_t>(wbytes);
    uint8_t * kr = alloc<uint8_t>(abytes);
    uint8_t * scr = alloc<uint8_t>(scr_bytes);
    if (alloc_rows > V) {
        const size_t wtail = size_t(alloc_rows - V) * size_t(H / 256) * 96u;
        const size_t atail = size_t(alloc_rows - V) * size_t(H / 256) * 20u;
        nemochonk_check(cudaMemsetAsync(w3 + size_t(V) * size_t(H / 256) * 96u, 0, wtail, s()), "zeroing verify head w3 tail");
        nemochonk_check(cudaMemsetAsync(kr + size_t(V) * size_t(H / 256) * 20u, 0, atail, s()), "zeroing verify head kr tail");
    }

    struct DevTmp {
        void * p = nullptr;
        ~DevTmp() noexcept { if (p) (void)cudaFree(p); }
    };
    const int chunk = std::min(V, 32768);
    DevTmp qraw_g, w8_g, sc_g;
    nemochonk_check(cudaMalloc(&qraw_g.p, size_t(chunk) * qrow), "allocating verify head raw stage");
    nemochonk_check(cudaMalloc(&w8_g.p, size_t(chunk) * size_t(H)), "allocating verify head i8 stage");
    nemochonk_check(cudaMalloc(&sc_g.p, size_t(chunk) * size_t(H / 16) * sizeof(__half)), "allocating verify head sc stage");

    std::vector<char> full_raw;
    std::unique_ptr<os::ReadFile> rf;
    const bool direct_disk = !t.make && t.parts.empty() && t.header.empty();
    if (!direct_disk) {
        full_raw = g.read(t);
    } else {
        const std::string & path = t.file.empty() ? g.path : t.file;
        rf = std::make_unique<os::ReadFile>(path);
        if (!rf->ok()) throw std::runtime_error("nemochonk: cannot open GGUF file " + path);
    }
    std::vector<char> chunk_raw(direct_disk ? size_t(chunk) * qrow : size_t(0));
    for (int r0 = 0; r0 < V; r0 += chunk) {
        const int nr = std::min(chunk, V - r0);
        const char * src = nullptr;
        if (direct_disk) {
            const size_t nbytes = size_t(nr) * qrow;
            const uint64_t off = t.offset + uint64_t(r0) * uint64_t(qrow);
            const int64_t got = rf->read_at(chunk_raw.data(), nbytes, off);
            if (got < 0 || size_t(got) != nbytes) throw std::runtime_error("nemochonk: short verify head GGUF read");
            src = chunk_raw.data();
        } else {
            src = full_raw.data() + size_t(r0) * qrow;
        }
        nemochonk_check(cudaMemcpyAsync(qraw_g.p, src, size_t(nr) * qrow, cudaMemcpyHostToDevice, s()),
                        "uploading verify head chunk");
        if (is_k6) tqllm_cuda::q6k_to_i8(qraw_g.p, static_cast<int8_t *>(w8_g.p), static_cast<__half *>(sc_g.p), nr, H, s());
        else tqllm_cuda::q8_0_to_i8(qraw_g.p, static_cast<int8_t *>(w8_g.p), static_cast<__half *>(sc_g.p), nr, H, s());
        tqllm_cuda::k3_from_i8h(static_cast<const int8_t *>(w8_g.p), static_cast<const __half *>(sc_g.p),
                                w3 + size_t(r0) * size_t(H / 256) * 96u,
                                kr + size_t(r0) * size_t(H / 256) * 20u,
                                int64_t(nr) * int64_t(H), s());
        synchronize();
    }
    tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(w3), 1, alloc_rows, H, 12, s());
    synchronize();
    vh_w3 = w3;
    vh_kr = kr;
    vh_scr = scr;
    vh_tiled = true;
    if (V >= 4096) {
        std::fprintf(stderr, "nemochonk: verify head K3T ready (%d x %d, %s, %.2f MiB)\n",
                     V, H, head.fmt->name(), double(wbytes + abytes + scr_bytes) / (1024.0 * 1024.0));
    }
}

bool NemoChonkCuda::can_use_verify_head(int n) const noexcept {
    if (!vh_w3 || !vh_kr || !vh_scr || n < 1 || n > kNemoChonkVerifyMax || !head.fmt || (cfg.hidden % 256) != 0)
        return false;
    const std::string_view hname(head.fmt->name());
    const int uid = head.fmt->u4h_id();
    return uid == 7 || uid == 18 || hname == "K6T" || hname == "Q8ET";
}

void NemoChonkCuda::run_verify_head_argmax(const __half * x_h, int n, int * out_tokens) {
    const std::string_view hname(head.fmt->name());
    const int uid = head.fmt->u4h_id();
    const int ncand = tqllm_cuda::k3_topk16_chunks(vh_w3, vh_kr, x_h, cfg.vocab, cfg.hidden, n, vh_scr, s(), vh_tiled);
    if (uid == 18 || hname == "Q8ET") {
        tqllm_cuda::q8e_merge_rescore_argmax(static_cast<const uint8_t *>(head.p), head.aux, hname == "Q8ET",
                                             x_h, vh_scr, ncand, cfg.hidden, n, reinterpret_cast<uint32_t *>(out_tokens), s());
    } else {
        tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(head.p), static_cast<const uint8_t *>(head.aux),
                                            hname == "K6T", x_h, vh_scr, ncand, cfg.hidden, n,
                                            reinterpret_cast<uint32_t *>(out_tokens), s());
    }
}


}  // namespace tqllm
