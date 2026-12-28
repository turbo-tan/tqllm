#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "debug.hpp"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "moe_kernels.cuh"
#include "nemochonk_kernels.cuh"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "staged_waves.hpp"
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

bool nc_trace_on() { return NemoChonkCuda::graph_trace_on(); }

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

int build_dedup_maps(const std::vector<int> & slot_ids, const std::vector<int> & asg_ids,
                     int topk, int * hg, int * hd) {
    const int ng = int(slot_ids.size());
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
            std::fill_n(r_gu, tqllm_cuda::kDedupStride, 0);
            r_gu[0] = slot;
            if (hd) {
                int * r_dn = hd + size_t(g) * size_t(tqllm_cuda::kDedupStride);
                std::fill_n(r_dn, tqllm_cuda::kDedupStride, 0);
                r_dn[0] = slot;
            }
        }
        int * r_gu = hg + size_t(g) * size_t(tqllm_cuda::kDedupStride);
        const int c = r_gu[1]++;
        r_gu[2 + c] = tok;
        r_gu[2 + tqllm_cuda::kDedupCols + c] = hd ? i : dst_asg;
        if (hd) {
            int * r_dn = hd + size_t(g) * size_t(tqllm_cuda::kDedupStride);
            r_dn[1] = c + 1;
            r_dn[2 + c] = i;
            r_dn[2 + tqllm_cuda::kDedupCols + c] = dst_asg;
        }
    }
    return n_groups;
}

}  // namespace

void NemoChonkCuda::finalize_a8_workspaces() {
    const int L = cfg.moe_latent_dim, K = cfg.n_expert_used, small_n = kNemoChonkCpuSmallMax;
    const int dummy = 0;
    const A8ExpertRoutes r_sm{nullptr, nullptr, nullptr, small_n, K};
    const A8ExpertRoutes r_grp{nullptr, &dummy, &dummy, chunk, K, cfg.n_expert, chunk};
    for (int mi = 0; mi < n_local_moe && size_t(mi) < moe_a8_fmts.size(); ++mi) {
        const WeightFormat * u_fmt = moe_a8_fmts[size_t(mi)][0];
        const WeightFormat * d_fmt = moe_a8_fmts[size_t(mi)][1];
        if (!u_fmt && !d_fmt) continue;
        const int F_mi = moe_ff_of(mi);
        if (u_fmt && size_t(mi) < moe_a8_in_desc.size() && moe_a8_in_desc[size_t(mi)].meta) {
            a8_shared_act_bytes = std::max(a8_shared_act_bytes, u_fmt->a8_act_bytes(L, chunk));
        }
        const auto sm = a8_expert_ws_need(u_fmt, d_fmt, L, F_mi, r_sm, /*paired=*/false);
        const auto grp = a8_expert_ws_need(u_fmt, d_fmt, L, F_mi, r_grp, /*paired=*/false);
        a8_exp_act_ws_bytes = std::max({a8_exp_act_ws_bytes, sm.act, grp.act});
        a8_exp_extra_ws_bytes = std::max({a8_exp_extra_ws_bytes, sm.extra, grp.extra});
    }
    // Dense A8 and routed expert A8 run strictly sequentially on stream s(): unify into one buffer
    // [a8_exp_extra_ws | a8_exp_act_ws] aliased with a8_dense_ws (eliminates prefill cudaMallocAsync churn).
    const size_t exp_act_off = (a8_exp_extra_ws_bytes + 15u) & ~size_t(15u);
    a8_dense_ws_bytes = std::max(a8_dense_ws_bytes, exp_act_off + a8_exp_act_ws_bytes);
    if (a8_dense_ws_bytes > 0) a8_dense_ws = allocate(a8_dense_ws_bytes);
    if (a8_exp_extra_ws_bytes > 0) a8_exp_extra_ws = a8_dense_ws;
    if (a8_exp_act_ws_bytes > 0) a8_exp_act_ws = static_cast<char *>(a8_dense_ws) + exp_act_off;
    if (a8_shared_act_bytes > 0) a8_shared_act_buf = allocate(a8_shared_act_bytes);
}

void NemoChonkCuda::project_2mat_experts_a8(int mi, const Mat & u, const Mat & d, const float * lat_p,
                                            const A8ExpertRoutes & routes, int act_rows, __nv_bfloat16 * out_b,
                                            const A8Act * pre_shared, const int * host_counts) {
    if (!lat_p) throw std::logic_error("nemochonk: A8 routed expert projection requires FP32 lat_p");
    const int F = moe_ff_of(mi);
    const int L = cfg.moe_latent_dim;
    int active_a = -1;
    if (routes.counts && host_counts) {
        active_a = 0;
        for (int s_i = 0; s_i < routes.slot_count; ++s_i)
            active_a += std::min(std::max(0, host_counts[s_i]), routes.list_stride);
        if (active_a <= 0) return;
    }
    const int max_up_a = (active_a > 0)
        ? active_a
        : (routes.counts ? std::min(routes.size(), routes.slot_count * routes.list_stride) : routes.size());
    A8Act shared{};
    if (pre_shared && pre_shared->q) {
        shared = *pre_shared;
    } else if (a8_shared_act_buf && routes.tokens > 0 &&
               mi >= 0 && size_t(mi) < moe_a8_in_desc.size() && moe_a8_in_desc[size_t(mi)].meta) {
        const Mat & desc = moe_a8_in_desc[size_t(mi)];
        const size_t sb = desc.fmt->a8_act_bytes(L, routes.tokens);
        if (sb > 0 && sb <= a8_shared_act_bytes) {
            shared = desc.fmt->a8_act_view(a8_shared_act_buf, L, routes.tokens);
            desc.fmt->act_a8(desc, lat_p, routes.tokens, L, shared, s());
        }
    }
    A8ExpertRoutes up_routes = routes;
    if (up_routes.counts) up_routes.host_counts = host_counts;
    const size_t up_act_b = shared.q ? 0u : u.fmt->a8_act_bytes(L, max_up_a);
    const size_t up_ex_b = u.fmt->expert_a8_extra_bytes(F, L, up_routes, false);
    u.fmt->expert_gateup_a8(u, {}, F, lat_p, up_routes, {expert_up_b}, {}, /*bf16=*/true, s(),
                            a8_ws_or_null(a8_exp_act_ws, a8_exp_act_ws_bytes, up_act_b, s()), shared,
                            a8_ws_or_null(a8_exp_extra_ws, a8_exp_extra_ws_bytes, up_ex_b, s()));
    A8ExpertRoutes dn_routes = up_routes;
    if (active_a > 0) {
        dn_routes.tokens = active_a;
        dn_routes.topk = 1;
    }
    const int max_dn_a = dn_routes.counts
        ? std::min(dn_routes.size(), dn_routes.slot_count * dn_routes.list_stride)
        : dn_routes.size();
    const size_t dn_act_b = d.fmt->a8_act_bytes(F, max_dn_a);
    const size_t dn_ex_b = d.fmt->expert_a8_extra_bytes(L, F, dn_routes, false);
    if (!d.fmt->expert_down_a8_bf16_clamped_relu_sqr(
            d, L, expert_up_b, cfg.relu_clamp, dn_routes, {out_b}, /*bf16=*/true, s(),
            a8_ws_or_null(a8_exp_act_ws, a8_exp_act_ws_bytes, dn_act_b, s()),
            a8_ws_or_null(a8_exp_extra_ws, a8_exp_extra_ws_bytes, dn_ex_b, s()))) {
        if (active_a > 0 && active_a < act_rows / 2) {
            nemochonk_cuda::clamped_relu_sqr_bf16_to_half_grouped(
                expert_up_b, expert_act_h, routes.counts, routes.assignments,
                routes.slot_count, routes.list_stride, F, cfg.relu_clamp, s());
        } else {
            nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, size_t(act_rows) * size_t(F), cfg.relu_clamp, s());
        }
        d.fmt->expert_down_a8(d, L, expert_act_h, dn_routes, {out_b}, /*bf16=*/true, s(),
                              a8_ws_or_null(a8_exp_act_ws, a8_exp_act_ws_bytes, dn_act_b, s()),
                              a8_ws_or_null(a8_exp_extra_ws, a8_exp_extra_ws_bytes, dn_ex_b, s()));
    }
}

void NemoChonkCuda::project_2mat_experts(int mi, const Mat & u, const Mat & d, const float * lat_p, const __half * xh,
                                         const int * slot_ids, int n, int topk, __nv_bfloat16 * out_b,
                                         const A8Act * pre_shared) {
    const bool u_a8 = u.fmt && u.fmt->has_expert_a8();
    const bool d_a8 = d.fmt && d.fmt->has_expert_a8();
    const A8ExpertRoutes routes{slot_ids, nullptr, nullptr, n, topk};
    if (u_a8 && d_a8) {
        project_2mat_experts_a8(mi, u, d, lat_p, routes, n * topk, out_b, pre_shared);
        return;
    }
    const int F = moe_ff_of(mi);
    const int L = cfg.moe_latent_dim;
    if (u_a8) {
        if (!lat_p) throw std::logic_error("nemochonk: A8 routed up projection requires FP32 lat_p");
        A8Act shared = (pre_shared && pre_shared->q) ? *pre_shared : A8Act{};
        const size_t up_act_b = shared.q ? 0u : u.fmt->a8_act_bytes(L, n * topk);
        const size_t up_ex_b = u.fmt->expert_a8_extra_bytes(F, L, routes, false);
        u.fmt->expert_gateup_a8(u, {}, F, lat_p, routes, {expert_up_b}, {}, /*bf16=*/true, s(),
                                a8_ws_or_null(a8_exp_act_ws, a8_exp_act_ws_bytes, up_act_b, s()), shared,
                                a8_ws_or_null(a8_exp_extra_ws, a8_exp_extra_ws_bytes, up_ex_b, s()));
    } else {
        u.fmt->expert_matvec(u, xh, expert_up_b, F, slot_ids, n, topk, /*per_expert_input=*/false, s());
    }
    nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, size_t(n) * size_t(topk) * size_t(F), cfg.relu_clamp, s());
    if (d_a8) {
        const size_t dn_act_b = d.fmt->a8_act_bytes(F, n * topk);
        const size_t dn_ex_b = d.fmt->expert_a8_extra_bytes(L, F, routes, false);
        d.fmt->expert_down_a8(d, L, expert_act_h, routes, {out_b}, /*bf16=*/true, s(),
                              a8_ws_or_null(a8_exp_act_ws, a8_exp_act_ws_bytes, dn_act_b, s()),
                              a8_ws_or_null(a8_exp_extra_ws, a8_exp_extra_ws_bytes, dn_ex_b, s()));
    } else {
        d.fmt->expert_matvec(d, expert_act_h, out_b, L, slot_ids, n, topk, /*per_expert_input=*/true, s());
    }
}

void NemoChonkCuda::project_2mat_experts_gemm(int mi, const Mat & u, const Mat & d, const float * lat_p, const __half * xh,
                                              const int * slot_ids, int n, int topk, int n_slots, __nv_bfloat16 * out_b,
                                              const int * host_counts, const A8Act * pre_shared) {
    const int F = moe_ff_of(mi);
    const int L = cfg.moe_latent_dim;
    if (!u.fmt || !d.fmt || !moe_slot_counts || !moe_slot_groups || n_slots <= 0 || n <= 0) {
        project_2mat_experts(mi, u, d, lat_p, xh, slot_ids, n, topk, out_b, pre_shared);
        return;
    }
    tqllm_cuda::moe_group_slots(slot_ids, n * topk, n_slots, n, moe_slot_counts, moe_slot_groups, s());
    if (u.fmt->has_expert_a8() && d.fmt->has_expert_a8()) {
        project_2mat_experts_a8(mi, u, d, lat_p,
                                {nullptr, moe_slot_counts, moe_slot_groups, n, topk, n_slots, n},
                                n * topk, out_b, pre_shared, host_counts);
        return;
    }
    const bool u_fused = !u.fmt->has_expert_a8() &&
        u.fmt->expert_gemm_clamped_relu_sqr_h(u, xh, expert_act_h, F, cfg.relu_clamp,
                                              moe_slot_counts, host_counts, moe_slot_groups,
                                              n, n_slots, topk, /*per_slot_input=*/false, s());
    if (!u_fused) {
        const bool u_ok = u.fmt->expert_gemm_with_host_counts(
            u, xh, expert_up_b, F, moe_slot_counts, host_counts, moe_slot_groups,
            n, n_slots, topk, /*per_slot_input=*/false, s());
        if (!u_ok) {
            u.fmt->expert_matvec(u, xh, expert_up_b, F, slot_ids, n, topk, /*per_slot_input=*/false, s());
        }
        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, size_t(n) * size_t(topk) * size_t(F), cfg.relu_clamp, s());
    }
    const bool d_ok = d.fmt->expert_gemm_with_host_counts(
        d, expert_act_h, out_b, L, moe_slot_counts, host_counts, moe_slot_groups,
        n, n_slots, topk, /*per_slot_input=*/true, s());
    if (!d_ok) {
        d.fmt->expert_matvec(d, expert_act_h, out_b, L, slot_ids, n, topk, /*per_slot_input=*/true, s());
    }
}

void NemoChonkCuda::project_2mat_experts_dedup(int mi, const Mat & u, const Mat & d, const float * lat_p, const __half * xh,
                                               const std::vector<int> & slot_ids, const std::vector<int> & asg_ids,
                                               int topk, int * h_gu, int * h_dn, int * h_slots, int * h_asg,
                                               __nv_bfloat16 * out_b, int dmap_off, const A8Act * pre_shared,
                                               int n_tokens) {
    const int ng = int(slot_ids.size());
    if (ng <= 0) return;
    const int F = moe_ff_of(mi);
    const int L = cfg.moe_latent_dim;

    if (u.fmt && d.fmt && u.fmt->has_expert_a8() && d.fmt->has_expert_a8() &&
        dmap_gu && h_gu && full_dev_slots && x3_dedup_groups_h) {
        int max_tok = -1;
        bool ok_asg = true;
        for (int i = 0; i < ng; ++i) {
            if (asg_ids[size_t(i)] < 0) { ok_asg = false; break; }
            max_tok = std::max(max_tok, asg_ids[size_t(i)] / topk);
        }
        // Use full logical token span so FITQ2/A8 split-K selection stays invariant across subset waves.
        const int n_tok = std::max(n_tokens, max_tok + 1);
        const int total_a = n_tok * topk;
        if (ok_asg && n_tok > 0 && size_t(total_a) <= x3_dedup_slice_ints &&
            size_t(total_a) <= size_t(chunk) * size_t(cfg.n_expert_used)) {
            const size_t base_el = size_t(dmap_off) * size_t(tqllm_cuda::kDedupStride);
            int * hg = h_gu + base_el;
            int * dg = dmap_gu + base_el;
            const int n_groups = build_dedup_maps(slot_ids, asg_ids, topk, hg, nullptr);
            const int ring = int((x3_dedup_seq++) & uint32_t(kX3DedupRing - 1));
            x3_dedup_up[size_t(ring)].wait("nemochonk: A8 dedup slots");
            int * hs = x3_dedup_groups_h + size_t(ring) * x3_dedup_slice_ints;
            std::fill_n(hs, size_t(total_a), -1);
            for (int i = 0; i < ng; ++i) hs[size_t(asg_ids[size_t(i)])] = slot_ids[size_t(i)];
            const size_t map_bytes = size_t(n_groups) * size_t(tqllm_cuda::kDedupStride) * sizeof(int);
            nemochonk_check(cudaMemcpyAsync(dg, hg, map_bytes, cudaMemcpyHostToDevice, s()), "uploading A8 dedup map");
            nemochonk_check(cudaMemcpyAsync(full_dev_slots, hs, size_t(total_a) * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), "uploading A8 dedup slots");
            x3_dedup_up[size_t(ring)].record(s(), "nemochonk: A8 dedup slots");
            const A8ExpertRoutes routes{full_dev_slots, nullptr, nullptr, n_tok, topk, 0, 0, dg, n_groups};
            project_2mat_experts_a8(mi, u, d, lat_p, routes, total_a, out_b, pre_shared);
            return;
        }
    }

    if (u.fmt && d.fmt && u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup() &&
        dmap_gu && dmap_dn && h_gu && h_dn) {
        const size_t base_el = size_t(dmap_off) * size_t(tqllm_cuda::kDedupStride);
        int * hg = h_gu + base_el;
        int * hd = h_dn + base_el;
        int * dg = dmap_gu + base_el;
        int * dd = dmap_dn + base_el;
        const int n_groups = build_dedup_maps(slot_ids, asg_ids, topk, hg, hd);
        const size_t map_bytes = size_t(n_groups) * size_t(tqllm_cuda::kDedupStride) * sizeof(int);
        nemochonk_check(cudaMemcpyAsync(dg, hg, map_bytes, cudaMemcpyHostToDevice, s()), "uploading dedup gu map");
        nemochonk_check(cudaMemcpyAsync(dd, hd, map_bytes, cudaMemcpyHostToDevice, s()), "uploading dedup dn map");
        u.fmt->expert_matvec_dedup(u, xh, expert_up_b, F, dg, n_groups, s());
        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, size_t(ng) * size_t(F), cfg.relu_clamp, s());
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
            x3_dedup_up[size_t(r)].wait(what);
            int * hg = x3_dedup_groups_h + size_t(r) * x3_dedup_slice_ints;
            fill_fn(hg);
            nemochonk_check(cudaMemcpyAsync(moe_slot_groups, hg, n_ints * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), what);
            x3_dedup_up[size_t(r)].record(s(), what);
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
            project_2mat_experts(mi, u, d, lat_p + size_t(min_tok) * size_t(L),
                                 xh + size_t(min_tok) * size_t(L), moe_slot_groups, n_loc, topk,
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
                                                              size_t(max_asg + 1) * size_t(F), cfg.relu_clamp, s());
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
        project_2mat_experts(mi, u, d, lat_p + size_t(t) * size_t(L),
                             xh + size_t(t) * size_t(L), expert_ids + off, 1, cnt, expert_tmp_b);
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

namespace {
enum class NemoChonkExpertDispatch { Dedup, Direct, Gemm };

NemoChonkExpertDispatch pick_expert_dispatch(const Mat & u, const Mat & d, int n, int K, bool has_dmap) {
    const int groups = n * K;
    if (n > 1 && n <= kNemoChonkCpuSmallMax && groups <= 1024 && has_dmap && u.fmt && d.fmt &&
        ((u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup()) ||
         (u.fmt->has_expert_a8() && d.fmt->has_expert_a8()))) {
        return NemoChonkExpertDispatch::Dedup;
    }
    if (n == 1 || (u.type == GGML_X3 && d.type == GGML_X3 && n <= kNemoChonkCpuSmallMax && groups <= 128)) {
        return NemoChonkExpertDispatch::Direct;
    }
    return NemoChonkExpertDispatch::Gemm;
}
}  // namespace

void NemoChonkCuda::run_full_bank_experts(int mi, int n, const float * lat_p, const A8Act * pre_shared) {
    const int L = cfg.moe_latent_dim, F = moe_ff_of(mi);
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const Mat u = bank->bank_mat(mi, 1);
    const Mat d = bank->bank_mat(mi, 2);
    const int * dev_tbl = moe_full_slot_of_dev[size_t(mi)];
    const int groups = n * K;
    const auto dispatch = pick_expert_dispatch(u, d, n, K, dmap_gu && dmap_dn);
    if (dispatch == NemoChonkExpertDispatch::Dedup) {
        if (u.fmt->has_expert_a8() && d.fmt->has_expert_a8()) {
            tqllm_cuda::moe_dedup_maps(expert_ids, dev_tbl, groups, K, full_dev_slots, dmap_gu, nullptr, groups, s());
            project_2mat_experts_a8(mi, u, d, lat_p,
                                    {full_dev_slots, nullptr, nullptr, n, K, 0, 0, dmap_gu, groups},
                                    groups, expert_down_b, pre_shared);
            return;
        }
        tqllm_cuda::moe_dedup_maps(expert_ids, dev_tbl, groups, K, full_dev_slots, dmap_gu, dmap_dn, groups, s());
        u.fmt->expert_matvec_dedup(u, expert_lat_h, expert_up_b, F, dmap_gu, groups, s());
        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, size_t(groups) * size_t(F), cfg.relu_clamp, s());
        d.fmt->expert_matvec_dedup(d, expert_act_h, expert_down_b, L, dmap_dn, groups, s());
        return;
    }
    tqllm_cuda::moe_dedup_maps(expert_ids, dev_tbl, groups, K, full_dev_slots, nullptr, nullptr, 0, s());
    if (dispatch == NemoChonkExpertDispatch::Direct) {
        project_2mat_experts(mi, u, d, lat_p, expert_lat_h, full_dev_slots, n, K, expert_down_b, pre_shared);
        return;
    }
    project_2mat_experts_gemm(mi, u, d, lat_p, expert_lat_h, full_dev_slots, n, K, E, expert_down_b, nullptr, pre_shared);
}

bool NemoChonkCuda::run_cpu_lane_misses(int mi, int n, const float * lat_p, const std::vector<int> & host_ids,
                                        bool save_verify, bool is_prefill, const A8Act * pre_shared) {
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
    uniq_gpu.resize(size_t(n_uniq_gpu));
    if (n_uniq_gpu > bank->slots(mi) || bank->fit_prefix(mi, uniq_gpu, 0, uniq_gpu.size()) < uniq_gpu.size()) return false;

    const bool prof_dec = !is_prefill && debug_on("profile");
    using PClock = std::chrono::steady_clock;
    auto pms = [](PClock::time_point a, PClock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_vram0 = prof_dec ? PClock::now() : PClock::time_point{};
    // 1) Queue VRAM hits + any synchronously promoted GPU miss FIRST so s() and miss_stream stay strictly FIFO
    //    when transient GPU scratch waves are queued next; flush GPU stream before CPU threads saturate cores.
    int dmap_off = 0;
    if (!gpu_ids.empty()) {
        const auto slots = (n > 1 || save_verify)
            ? bank->prepare_verify(mi, gpu_ids, n, /*defer_heat=*/save_verify)
            : bank->prepare(mi, gpu_ids);
        const Mat gpu_u = bank->up();
        const Mat gpu_d = bank->down();
        const auto & gpu_missed = bank->last_missed();
        if (n == 1) {
            int n_gpu_hit_1 = 0, n_gpu_prom_1 = 0;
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
                project_2mat_experts(mi, gpu_u, gpu_d, lat_p, expert_lat_h, expert_ids, 1, n_gpu_hit_1, expert_tmp_b, pre_shared);
                nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids, expert_down_b, n_gpu_hit_1, L, s());
            }
            if (n_gpu_prom_1 > 0) {
                bank->wait_misses();
                project_2mat_experts(mi, gpu_u, gpu_d, lat_p, expert_lat_h, expert_ids + n_gpu_hit_1, 1, n_gpu_prom_1, expert_tmp_b, pre_shared);
                nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids + n_gpu_hit_1, expert_down_b, n_gpu_prom_1, L, s());
            }
            dmap_off = ng;
        } else {
            std::vector<int> hit_slots, hit_asg, prom_slots, prom_asg;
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
                project_2mat_experts_dedup(mi, gpu_u, gpu_d, lat_p, expert_lat_h, hit_slots, hit_asg, K,
                                           pinned_dmap_gu, pinned_dmap_dn, pinned_slots, pinned_asg, expert_down_b, 0,
                                           pre_shared, n);
                dmap_off += int(hit_slots.size());
            }
            if (!prom_slots.empty()) {
                bank->wait_misses();
                project_2mat_experts_dedup(mi, gpu_u, gpu_d, lat_p, expert_lat_h, prom_slots, prom_asg, K,
                                           pinned_dmap_gu, pinned_dmap_dn, pinned_slots + dmap_off,
                                           pinned_asg + dmap_off, expert_down_b, dmap_off, pre_shared, n);
                dmap_off += int(prom_slots.size());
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

    const size_t slot_b = mean_moe_slot_bytes(mi);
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
        bank->begin_cpu_lane_fetch(mi, miss_uniq_ids, fetch, /*is_decode=*/!is_prefill);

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
        int scr_group = 0;  // the scratch half the next wave goes to

        auto launch_gpu_scratch_waves = [&](const std::vector<size_t> & gpu_u) {
            if (gpu_u.empty() || scr_half <= 0) return;
            struct Wave { MixedExpertCache::TransientScratchBatch batch; size_t beg, cnt; };
            size_t staged = 0;
            StagedWaves<MixedExpertCache, Wave> waves(*bank, [&](int grp) -> std::optional<Wave> {
                if (staged >= gpu_u.size()) return std::nullopt;
                const size_t beg = staged, cnt = std::min(size_t(scr_half), gpu_u.size() - beg);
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
                staged += cnt;
                return Wave{bank->stage_transient_scratch(mi, we, wp, grp, has_rm ? wrm.data() : nullptr), beg, cnt};
            }, scr_group);
            waves.run([&](const Wave & w, int grp) {
                std::vector<int> w_slots, w_asg;
                w_slots.reserve(w.cnt * size_t(n));
                w_asg.reserve(w.cnt * size_t(n));
                for (size_t i = 0; i < w.cnt; ++i) {
                    const int slot = w.batch.slot_base + int(i);
                    for (int a : asgs_of_u[gpu_u[w.beg + i]]) {
                        w_slots.push_back(slot);
                        w_asg.push_back(a);
                    }
                }
                bank->wait_transient_scratch(grp);
                project_2mat_experts_dedup(mi, w.batch.up, w.batch.down, lat_p, expert_lat_h, w_slots, w_asg, K,
                                           pinned_dmap_gu, pinned_dmap_dn, pinned_slots + dmap_off,
                                           pinned_asg + dmap_off, expert_down_b, dmap_off, pre_shared, n);
                dmap_off += int(w_asg.size());
            });
            scr_group = waves.next_group();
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

        // Pre-decide disk CPU vs GPU scratch placement once from deterministic tier admission state
        // before consuming completed reads, so placement and GPU wave order never depend on arrival order.
        std::vector<size_t> disk_gpu_all;
        std::vector<int> disk_gpu_pos;
        if (!disk_u.empty()) {
            disk_gpu_pos.assign(n_uniq, -1);
            if (allow_scr && scr_half > 0 && slot_b > 0) {
                std::vector<uint8_t> admitted(n_uniq, 0u);
                for (size_t m = 0; m < fetch.miss_pos.size() && m < fetch.miss_blocks.size(); ++m) {
                    const size_t u = fetch.miss_pos[m];
                    if (u < n_uniq && fetch.miss_blocks[m] >= 0) admitted[u] = 1u;
                }
                std::vector<int> disk_counts(disk_u.size());
                std::vector<uint8_t> disk_pinned(disk_u.size(), 0u);
                for (size_t i = 0; i < disk_u.size(); ++i) {
                    const size_t u = disk_u[i];
                    disk_counts[i] = int(asgs_of_u[u].size());
                    disk_pinned[i] = admitted[u];
                }
                const auto to_gpu = host_tier_plan_disk_scratch_split(
                    disk_counts, disk_pinned, slot_b, cpu_exec->threads(), pcie_gbps, cpu_cost, host_ddr_gbps, 64);
                for (size_t i = 0; i < disk_u.size(); ++i) {
                    if (to_gpu[i]) {
                        disk_gpu_pos[disk_u[i]] = int(disk_gpu_all.size());
                        disk_gpu_all.push_back(disk_u[i]);
                    }
                }
            }
        }

        // 2a) Launch GPU transient-scratch waves BEFORE CPU execution so PCIe H2D + GPU GEMV overlap with CPU!
        if (trace) {
            for (size_t u : gpu_scr_u) tr_scr.push_back(miss_uniq_ids[u]);
            for (size_t u : cpu_ram_u) tr_cpu.push_back(miss_uniq_ids[u]);
            for (size_t u : disk_u) {
                if (disk_gpu_pos[u] >= 0) tr_scr.push_back(-1 - miss_uniq_ids[u]);
                else tr_cpu.push_back(-1 - miss_uniq_ids[u]);
            }
        }
        if (prof_dec) dec_prof.gpu_scr_exps += uint64_t(gpu_scr_u.size());
        launch_gpu_scratch_waves(gpu_scr_u);

        // 2b) Run CPU RAM-hit misses while GPU runs VRAM hits + transient scratch waves in parallel
        bool x_ready = false;
        auto ensure_cpu_x = [&]() {
            if (x_ready) return;
            const auto t_xs0 = prof_dec ? PClock::now() : PClock::time_point{};
            wait_cpu_x();
            cpu_out_up.wait("nemochonk: CPU-lane outputs");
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
        //     Pre-assign deterministic output rows in `disk_u` order, run each CPU-bound disk expert
        //     individually (ne = 1) so K-slice FP32 reduction order (FITQ2/X3) never varies with arrival grouping,
        //     and emit GPU scratch waves in canonical `disk_gpu_all` order with fixed `scr_half` boundaries so
        //     HostTier `touch_for_dma` LRU order, `tier_epoch` count, and GPU dedup waves never depend on timing.
        if (!disk_u.empty()) {
            std::vector<int> disk_out_base(n_uniq, -1);
            for (size_t u : disk_u) {
                if (disk_gpu_pos[u] >= 0) continue;
                disk_out_base[u] = int(cpu_out_asg.size());
                for (int a : asgs_of_u[u]) cpu_out_asg.push_back(a);
            }
            std::vector<uint8_t> disk_gpu_ready(disk_gpu_all.size(), 0u);
            size_t disk_gpu_sent = 0;
            std::vector<size_t> gpu_wave_u;
            gpu_wave_u.reserve(size_t(std::max(0, scr_half)));
            auto execute_disk_batch = [&](const std::vector<size_t> & batch_u) {
                if (batch_u.empty()) return;
                bool any_cpu = false;
                for (size_t u : batch_u) {
                    if (disk_gpu_pos[u] >= 0) disk_gpu_ready[size_t(disk_gpu_pos[u])] = 1u;
                    else any_cpu = true;
                }
                while (disk_gpu_sent < disk_gpu_all.size()) {
                    const size_t wend = std::min(disk_gpu_all.size(), disk_gpu_sent + size_t(scr_half));
                    bool wave_ready = true;
                    for (size_t k = disk_gpu_sent; k < wend; ++k) {
                        if (!disk_gpu_ready[k]) { wave_ready = false; break; }
                    }
                    if (!wave_ready) break;
                    gpu_wave_u.assign(disk_gpu_all.begin() + ptrdiff_t(disk_gpu_sent),
                                      disk_gpu_all.begin() + ptrdiff_t(wend));
                    if (prof_dec) dec_prof.gpu_scr_exps += uint64_t(gpu_wave_u.size());
                    launch_gpu_scratch_waves(gpu_wave_u);
                    disk_gpu_sent = wend;
                }
                if (any_cpu) {
                    const auto t_de0 = prof_dec ? PClock::now() : PClock::time_point{};
                    ensure_cpu_x();
                    for (size_t u : batch_u) {
                        if (disk_gpu_pos[u] >= 0) continue;
                        const int id = miss_uniq_ids[u];
                        const char * ptr = fetch.ptrs[u];
                        const bool is_rm = (u < fetch.ptr_row_major.size() && fetch.ptr_row_major[u] != 0u);
                        ram_asgs.clear();
                        int out_row = disk_out_base[u];
                        for (int a : asgs_of_u[u]) ram_asgs.push_back({a / K, out_row++, id, ptr});
                        if (ram_asgs.empty()) continue;
                        HostTierCpuLayerDesc desc = moe_cpu_desc[size_t(mi)];
                        if (is_rm) desc.down_col_major = false;
                        cpu_exec->run(desc, cpu_x_f32.data(), n,
                                      ram_asgs.data(), int(ram_asgs.size()), pinned_cpu_out);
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
            std::vector<size_t> rem_disk_u;
            rem_disk_u.reserve(disk_u.size());
            for (size_t u : disk_u) {
                if (disk_handled[u]) continue;
                const char * ptr = (u < fetch.ptrs.size()) ? fetch.ptrs[u] : nullptr;
                if (!ptr) throw std::logic_error("nemochonk: host tier returned null block after finish_cpu_lane_fetch");
                rem_disk_u.push_back(u);
            }
            execute_disk_batch(rem_disk_u);
        } else {
            bank->finish_cpu_lane_fetch(fetch);
            guard.fetched = true;
        }
    }  // releases host-tier pins safely

    if (!cpu_out_asg.empty()) {
        const int nc = int(cpu_out_asg.size());
        std::copy_n(cpu_out_asg.data(), nc, pinned_cpu_asg);
        nemochonk_check(cudaMemcpyAsync(cpu_out_dev_b, pinned_cpu_out,
                                        size_t(nc) * size_t(L) * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, s()), "uploading CPU expert outputs");
        nemochonk_check(cudaMemcpyAsync(cpu_asg_dev_ids, pinned_cpu_asg, size_t(nc) * sizeof(int),
                                        cudaMemcpyHostToDevice, s()), "uploading CPU asg IDs");
        cpu_out_up.record(s(), "nemochonk: CPU-lane outputs");
        nemochonk_cuda::scatter_rows_bf16(cpu_out_dev_b, cpu_asg_dev_ids, expert_down_b, nc, L, s());
    }

    if (trace) {
        wait_cpu_x();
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
    const bool fitq2_scan_bypass_only = fitq2_experts && host_tier_scan_bypass && !host_tier_copy_back;
    const size_t max_bytes = nemochonk_deferred_async_promote_bytes(
        multi_gpu, fitq2_scan_bypass_only, host_tier_partial_ram, max_moe_slot_bytes, max_promotes);
    (void)bank->promote_async_batch(batch, max_bytes);
}

bool NemoChonkCuda::moe_shared_a8_view(int mi, const float * lat_p, int n, A8Act & out, bool run_act) const {
    if (!lat_p || !a8_shared_act_buf || n <= 0 || mi < 0 || size_t(mi) >= moe_a8_in_desc.size()) return false;
    const Mat & desc = moe_a8_in_desc[size_t(mi)];
    if (!desc.meta) return false;
    const size_t sb = desc.fmt->a8_act_bytes(cfg.moe_latent_dim, n);
    if (sb == 0 || sb > a8_shared_act_bytes) return false;
    out = desc.fmt->a8_act_view(a8_shared_act_buf, cfg.moe_latent_dim, n);
    if (run_act) desc.fmt->act_a8(desc, lat_p, n, cfg.moe_latent_dim, out, s());
    return true;
}

const float * NemoChonkCuda::emit_moe_route_and_latent(const NemoChonkLayer & w, const float * norm_in,
                                                       const __half * norm_h, int n, bool overlap_ready,
                                                       bool full_gpu, bool need_lat_h, bool copy_cpu_x,
                                                       const char * tag) {
    const int E = cfg.n_expert, K = cfg.n_expert_used, L = cfg.moe_latent_dim;
    const float * rl_p = nullptr;
    const float * lat_p = nullptr;
    const bool split_early = overlap_ready && !full_gpu && !w.moe_pre_fused.p;
    A8Act pre_a8{};
    const A8Act * sa = nullptr;
    if (split_early) {
        // Signal route_ev as soon as routed IDs land on host, overlapping latent_down + f32_to_half +
        // D2H(pinned_cpu_x) + mixer + shared FFN with host bank/HostTier lookup.
        sa = (w.moe_pre_a8_share && prepare_shared_a8(w.router, norm_in, n, pre_a8)) ? &pre_a8 : nullptr;
        project(w.router, norm_in, norm_h, route_logits, n, sa);
        rl_p = route_logits;
    } else {
        project_moe_pre(w, norm_in, norm_h, n, rl_p, lat_p);
    }
    moe_common::route_sigmoid_topk(rl_p, w.router_bias, expert_ids, route_weights, E, K,
                                   cfg.expert_weights_norm, cfg.routed_scale, cfg.router_bias_on_logits, n, s());
    if (overlap_ready && !full_gpu) {
        nemochonk_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(n) * size_t(K) * sizeof(int),
                                        cudaMemcpyDeviceToHost, s()), tag);
        record_stream_event(route_ev.get(), tag);
    }
    if (split_early) {
        project(w.latent_down, norm_in, norm_h, lat_buf, n, sa);
        lat_p = lat_buf;
    }
    if (overlap_ready) {
        if (need_lat_h) common::f32_to_half(lat_p, expert_lat_h, n * L, s());
        if (!full_gpu && copy_cpu_x) {
            nemochonk_check(cudaMemcpyAsync(pinned_cpu_x, expert_lat_h, size_t(n) * size_t(L) * sizeof(__half),
                                            cudaMemcpyDeviceToHost, s()), tag);
            record_stream_event(cpu_x_ev.get(), tag);
        }
    }
    return lat_p;
}

void NemoChonkCuda::run_moe_routed_experts(const NemoChonkLayer & w, const float * lat_p, int n,
                                           bool is_prefill, bool save_verify, bool overlap_ready, bool full_gpu,
                                           bool skip_det_tick, bool defer_combine_post, bool pre_shared_ready,
                                           bool cpu_x_staged) {
    const int mi = w.moe_idx;
    const int L = cfg.moe_latent_dim, F = moe_ff_of(mi);
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const bool unbanked = (w.float_experts[0].p != nullptr);
    // The CPU lane and the GPU kernels round apart, so residency picks output bits: one deterministic epoch per call.
    if (bank && !skip_det_tick) bank->det_tick();
    const bool use_cpu = !unbanked && !full_gpu && overlap_ready && cpu_x_staged && n <= kNemoChonkCpuSmallMax &&
                         n * K <= HostTierCpuExec::kMaxAssign && bank != nullptr &&
                         cpu_lane_active(mi) && bank->bank_ready(mi);
    const bool lu_h = mat_wants_half(w.latent_up, n);
    const bool track_decode_disk = !is_prefill && host_tier_enabled_in_bank && host_tier;
    const uint64_t disk_before = track_decode_disk
                                     ? (host_tier->stats().loads + host_tier->stats().stream_reads)
                                     : 0u;

    A8Act exp_shared{};
    const A8Act * pre_shared =
        (!unbanked && moe_shared_a8_view(mi, lat_p, n, exp_shared, !pre_shared_ready)) ? &exp_shared : nullptr;

    if (unbanked) {
        moe_common::expert_matvec_f32(static_cast<const float *>(w.float_experts[0].p), lat_p, expert_up_f,
                                      F, L, expert_ids, n, K, false, s());
        nemochonk_cuda::clamped_relu_sqr_f32(expert_up_f, expert_act_f, nullptr, size_t(n) * size_t(K) * size_t(F), cfg.relu_clamp, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(w.float_experts[1].p), expert_act_f, routed_lat_f,
                                      L, F, expert_ids, n, K, true, s());
        nemochonk_cuda::moe_combine_rmsnorm_f32(routed_lat_f, route_weights, w.routed_norm, routed_norm_buf,
                                                lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
    } else if (full_gpu) {
        run_full_bank_experts(mi, n, lat_p, pre_shared);
        if (!defer_combine_post) {
            nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                     lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
        }
    } else {
        std::vector<int> host_ids;
        const bool prof_rw = !is_prefill && debug_on("profile");
        const auto t_rw0 = prof_rw ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (overlap_ready) {
            nemochonk_check(cudaEventSynchronize(route_ev.get()), "waiting for shortcut router");
            host_ids.assign(pinned_experts, pinned_experts + size_t(n) * size_t(K));
        } else {
            if (mi < 0 || size_t(mi) >= moe_is_a8.size() || !moe_is_a8[size_t(mi)]) {
                common::f32_to_half(lat_p, expert_lat_h, n * L, s());
            }
            host_ids.resize(size_t(n) * size_t(K));
            nemochonk_check(cudaMemcpyAsync(host_ids.data(), expert_ids, host_ids.size() * sizeof(int),
                                            cudaMemcpyDeviceToHost, s()), "reading batch routed IDs");
            synchronize();
        }
        if (prof_rw) {
            dec_prof.route_wait_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_rw0).count();
        }
        if (save_verify && size_t(mi) < verify_pending.moe_routes.size()) {
            verify_pending.moe_routes[size_t(mi)] = host_ids;
        }

        const bool handled = use_cpu && run_cpu_lane_misses(mi, n, lat_p, host_ids, save_verify, is_prefill, pre_shared);
        if (!handled && nc_trace_on()) {
            std::vector<int> res;
            for (int id : host_ids) if (bank->bank_ready(mi) && bank->resident(mi, id)) res.push_back(id);
            std::fprintf(stderr, "NCPT mi=%d n=%d pf=%d GPUONLY use_cpu=%d ready=%d res=%s all=%s\n", mi, n, int(is_prefill),
                         int(use_cpu), int(bank->bank_ready(mi)), trace_ids(res).c_str(), trace_ids(host_ids).c_str());
        }
        if (!handled) {
            if (n == 1 && !save_verify) {
                const auto slots = is_prefill
                    ? bank->prepare_prefill_lot(mi, host_ids, 0, prefill_lot_scan())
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
                    project_2mat_experts(mi, u, d, lat_p, expert_lat_h, expert_ids, 1, n_hit, expert_tmp_b, pre_shared);
                    nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids, expert_down_b, n_hit, L, s());
                    bank->wait_misses();
                    project_2mat_experts(mi, u, d, lat_p, expert_lat_h, expert_ids + n_hit, 1, n_miss, expert_tmp_b, pre_shared);
                    nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids + n_hit, expert_down_b, n_miss, L, s());
                } else {
                    std::copy_n(slots.data(), K, pinned_slots);
                    nemochonk_check(cudaMemcpyAsync(expert_ids, pinned_slots, size_t(K) * sizeof(int),
                                                    cudaMemcpyHostToDevice, s()), "uploading slot IDs");
                    if (n_miss > 0) bank->wait_misses();
                    project_2mat_experts(mi, u, d, lat_p, expert_lat_h, expert_ids, 1, K, expert_down_b, pre_shared);
                }
            } else {
                const NemoChonkSlotPlanGuard plan_guard(*bank, mi);
                const int bank_cap = plan_guard.cap;
                const int tier_wave_cap = (host_tier_enabled_in_bank && host_tier)
                    ? std::max(K, host_tier->class_active_blocks(mi) / (host_tier_copy_back ? 2 : 1))
                    : bank_cap;
                int wave_slots = bank_cap;
                if (bank_cap < E && host_tier_enabled_in_bank && host_tier && (!is_prefill || !host_tier_scan_bypass)) {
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
                        if (e < 0 || e >= E)
                            throw std::runtime_error("nemochonk: routed expert " + std::to_string(e) + " of assignment " + std::to_string(a) +
                                                     " is outside the model's " + std::to_string(E));
                        if (seen[size_t(e)]) continue;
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
                    const size_t slot_b = mean_moe_slot_bytes(mi);
                    if (res_first_ok && overlap_ready && cpu_x_staged && ready && cpu_lane_active(mi) && !cold_uniq.empty() &&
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
                        const HostTierCpuTiming * cpu_cost =
                            (size_t(mi) < moe_cpu_cost.size() && moe_cpu_cost[size_t(mi)].valid())
                                ? &moe_cpu_cost[size_t(mi)]
                                : nullptr;
                        const int max_cpu_asgs = int(std::min<size_t>(cpu_pf_max_asg, size_t(std::numeric_limits<int>::max())));
                        std::vector<int> cpu_cand = host_tier_select_prefill_cpu_experts(
                            buckets, res_mask, in_tier_mask, slot_b, cpu_exec->threads(), pcie_gbps, disk_gbps,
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
                                wait_cpu_x();
                                cpu_out_up.wait("nemochonk: CPU-lane outputs");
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
                        lot_slots_up[size_t(buf)].wait("nemochonk: prefill lot slots");
                        lot_h_counts.assign(size_t(n_slots), 0);
                        int * ps = pinned_slots + size_t(buf) * size_t(chunk) * size_t(K);
                        for (int a = 0; a < total_asg; ++a) {
                            const int sl = slot_of[size_t(host_ids[size_t(a)])];
                            ps[a] = sl;
                            if (sl >= 0 && sl < n_slots) ++lot_h_counts[size_t(sl)];
                        }
                        nemochonk_check(cudaMemcpyAsync(expert_ids, ps, size_t(total_asg) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()), "uploading prefill lot slot IDs");
                        lot_slots_up[size_t(buf)].record(s(), "nemochonk: prefill lot slots");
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

                    using ScrWave = ExpertWave<MixedExpertCache>;
                    size_t scr_staged = 0;
                    StagedWaves<MixedExpertCache, ScrWave> scr_waves(*bank, [&](int grp) -> std::optional<ScrWave> {
                        ScrWave w;
                        if (!stage_expert_wave(*bank, mi, scr_cold_ids, scr_cold_ptrs, scr_half, grp, scr_staged, w)) return std::nullopt;
                        return w;
                    });

                    auto run_expert_lot = [&](const std::vector<int> & lot_experts, bool protect) -> bool {
                        if (lot_experts.empty()) return true;
                        const auto lot_slots = bank->prepare_prefill_lot(mi, lot_experts, 0, protect);
                        bank->wait_misses();
                        const Mat u = bank->up(), d = bank->down();
                        if (!expert_gemm_eligible(u.fmt) || !expert_gemm_eligible(d.fmt)) return false;
                        std::vector<int> slot_of(size_t(E), -1);
                        for (size_t i = 0; i < lot_experts.size(); ++i) slot_of[size_t(lot_experts[i])] = lot_slots[i];
                        upload_lot_slots(slot_of, bank_cap);
                        project_2mat_experts_gemm(mi, u, d, lat_p, expert_lat_h, expert_ids, n, K, bank_cap, expert_down_b,
                                                  lot_h_counts.data(), pre_shared);
                        return true;
                    };

                    did_res_first = true;
                    scr_waves.begin();  // uploads while the resident experts compute

                    if (!res_uniq.empty()) {
                        if (!run_expert_lot(res_uniq, false)) did_res_first = false;
                    }
                    if (did_res_first) {
                        scr_waves.run([&](const ScrWave & w, int grp) {
                            std::vector<int> slot_of(size_t(E), -1);
                            for (size_t i = 0; i < w.ids.size(); ++i) slot_of[size_t(w.ids[i])] = w.slots[i];
                            bank->wait_transient_scratch(grp);
                            upload_lot_slots(slot_of, scr_slots);
                            project_2mat_experts_gemm(mi, w.batch.up, w.batch.down, lat_p, expert_lat_h, expert_ids,
                                                      n, K, scr_slots, expert_down_b, lot_h_counts.data(), pre_shared);
                        });
                    } else {
                        scr_waves.drop();
                    }
                    sort_cold_by_disk_order(mi, lot_cold_ids, /*fallback_id_sort=*/false);
                    const int rem_blocks = host_tier_enabled_in_bank && host_tier
                        ? std::max(0, host_tier->class_active_blocks(mi) - int(async_cpu_guard.ext_blocks.size()))
                        : cold_wave;
                    const int avail_blocks = (host_tier_enabled_in_bank && host_tier)
                        ? std::max(1, rem_blocks / ((!host_tier_scan_bypass && host_tier_copy_back) ? 2 : 1))
                        : cold_wave;
                    int eff_cold_wave = std::max(1, std::min(cold_wave, avail_blocks));
                    if (host_tier_scan_bypass) eff_cold_wave = std::min(eff_cold_wave, 8);
                    for (size_t off = 0, cnt = 0; did_res_first && off < lot_cold_ids.size(); off += cnt) {
                        cnt = bank->fit_prefix(mi, lot_cold_ids, off, size_t(eff_cold_wave));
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
                            cpu_out_up.record(s(), "nemochonk: CPU-lane outputs");
                            nemochonk_cuda::scatter_rows_bf16(cpu_out_dev_b, cpu_asg_dev_ids, expert_down_b, nc, L, s());
                        }
                    }
                }

                if (!did_res_first) {
                    const auto waves = stacked_expert_waves(host_ids, K, wave_slots, [&](const std::vector<int> & ids) {
                        return bank->fit_prefix(mi, ids, 0, ids.size()) == ids.size();
                    });
                    for (size_t wi = 0; wi < waves.size(); ++wi) {
                        const auto & wave = waves[wi];
                        const int first = wave.first;
                        const int count = wave.tokens;
                        const std::vector<int> slice(host_ids.begin() + ptrdiff_t(first * K),
                                                     host_ids.begin() + ptrdiff_t((first + count) * K));
                        // Full-capacity bank (bank_cap >= E) on a rank with an attached HostExpertTier:
                        // keep single-wave dispatch for numerical parity with run_full_bank_experts(),
                        // but pre-stage missing experts in <= tier_wave_cap lots so HostExpertTier::ensure()
                        // never overflows when missing > class_active_blocks(mi).
                        if (bank_cap >= E && host_tier_enabled_in_bank && host_tier &&
                            (!is_prefill || !host_tier_scan_bypass) && tier_wave_cap < E) {
                            std::vector<uint8_t> seen(size_t(E), 0u);
                            std::vector<int> missing;
                            const bool ready = bank->bank_ready(mi);
                            for (int e : slice) {
                                if (e < 0 || e >= E || seen[size_t(e)]) continue;
                                seen[size_t(e)] = 1u;
                                if (!ready || !bank->resident(mi, e)) missing.push_back(e);
                            }
                            if (int(missing.size()) > tier_wave_cap) {
                                for (size_t off = 0; off < missing.size(); off += size_t(tier_wave_cap)) {
                                    const size_t end = std::min(missing.size(), off + size_t(tier_wave_cap));
                                    std::vector<int> lot(missing.begin() + ptrdiff_t(off),
                                                         missing.begin() + ptrdiff_t(end));
                                    (void) bank->prepare(mi, lot);
                                    bank->wait_misses();
                                }
                            }
                        }
                        const auto slots = is_prefill
                            ? bank->prepare_prefill_lot(mi, slice, 0, prefill_lot_scan())
                            : (save_verify ? bank->prepare_verify(mi, slice, count, /*defer_heat=*/true)
                                           : bank->prepare(mi, slice));
                        bank->wait_misses();
                        if (wi > 0) synchronize();
                        const Mat u = bank->up(), d = bank->down();
                        const float * wave_lat_p = lat_p + size_t(first) * size_t(L);
                        const A8Act * wave_shared = (first == 0) ? pre_shared : nullptr;
                        const __half * wave_xh = expert_lat_h + size_t(first) * size_t(L);
                        __nv_bfloat16 * wave_out = expert_down_b + size_t(first) * size_t(K) * size_t(L);

                        const int wave_groups = count * K;
                        const auto dispatch = pick_expert_dispatch(u, d, count, K, dmap_gu && dmap_dn);
                        if (dispatch == NemoChonkExpertDispatch::Dedup) {
                            std::vector<int> wave_asg(static_cast<size_t>(wave_groups));
                            for (size_t i = 0; i < wave_asg.size(); ++i) wave_asg[i] = int(i);
                            project_2mat_experts_dedup(mi, u, d, wave_lat_p, wave_xh, slots, wave_asg, K,
                                                       pinned_dmap_gu, pinned_dmap_dn, pinned_slots, pinned_asg, wave_out,
                                                       0, wave_shared);
                        } else {
                            int * wave_ids = expert_ids + first * K;
                            std::copy_n(slots.data(), slots.size(), pinned_slots);
                            nemochonk_check(cudaMemcpyAsync(wave_ids, pinned_slots, slots.size() * sizeof(int),
                                                            cudaMemcpyHostToDevice, s()), "uploading wave slot IDs");
                            if (dispatch == NemoChonkExpertDispatch::Direct) {
                                project_2mat_experts(mi, u, d, wave_lat_p, wave_xh, wave_ids, count, K, wave_out, wave_shared);
                            } else {
                                std::vector<int> wave_counts(size_t(bank_cap), 0);
                                for (int sl : slots) {
                                    if (sl >= 0 && sl < bank_cap) ++wave_counts[size_t(sl)];
                                }
                                project_2mat_experts_gemm(mi, u, d, wave_lat_p, wave_xh, wave_ids, count, K, bank_cap, wave_out,
                                                          wave_counts.data(), wave_shared);
                            }
                        }
                    }
                }
            }
        }

        if (!defer_combine_post) {
            nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                     lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
        }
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
    if (!defer_combine_post) {
        project(w.latent_up, routed_norm_buf, lu_h ? input_half : nullptr, routed_out_buf, n);
    }
}

void NemoChonkCuda::capture_moe_inputs(const NemoChonkLayer & w, const float * lat, const int * ids, const float * weights, int n) {
    const bool head = &w == &mtp.layer;
    int layer = -1;
    if (head) {
        layer = cfg.n_layer;
    } else {
        for (size_t i = 0; i < local.size(); ++i) {
            if (&local[i] == &w) {
                layer = lo + int(i);
                break;
            }
        }
        if (layer < 0) return;
    }
    if (!moe_dump->wants(layer)) return;
    const size_t picks = size_t(n) * size_t(cfg.n_expert_used), values = size_t(n) * size_t(cfg.moe_latent_dim);
    std::vector<float> x(values), wh(picks);
    std::vector<int32_t> ih(picks);
    nemochonk_check(cudaMemcpyAsync(x.data(), lat, values * 4, cudaMemcpyDeviceToHost, s()), "capturing expert inputs");
    nemochonk_check(cudaMemcpyAsync(ih.data(), ids, picks * 4, cudaMemcpyDeviceToHost, s()), "capturing expert routes");
    nemochonk_check(cudaMemcpyAsync(wh.data(), weights, picks * 4, cudaMemcpyDeviceToHost, s()), "capturing expert weights");
    synchronize();
    std::vector<__half> xh(values);
    for (size_t i = 0; i < values; ++i) xh[i] = __float2half_rn(x[i]);
    moe_dump->write(layer, n, cfg.moe_latent_dim, cfg.n_expert_used, xh.data(), ih.data(), wh.data(), nullptr);
}

// Unified Shortcut-MoE block (decode n == 1, verify n = 2..8, and chunked prefill n = 1..1024).
void NemoChonkCuda::run_block_moe(const NemoChonkLayer & w, int pos, int n, bool is_prefill, bool save_verify,
                                  const int * d_pos, const NemoChonkDsaGraphPlan * dsa_plan, bool assume_full_gpu,
                                  int layer_slot_idx) {
    const int H = cfg.hidden, L = cfg.moe_latent_dim;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const int mi = w.moe_idx;
    const bool unbanked = !assume_full_gpu && (w.float_experts[0].p != nullptr);
    const bool overlap_ready = assume_full_gpu || (!unbanked && bank != nullptr);
    const bool full_gpu = assume_full_gpu || (overlap_ready && try_activate_full_bank(mi));
    const bool use_cpu = overlap_ready && !full_gpu && cpu_lane_active(mi) && bank->bank_ready(mi) &&
                         (n <= kNemoChonkCpuSmallMax || is_prefill);
    const bool sc_h = w.moe_pre_fused.p ? mat_wants_half(w.moe_pre_fused, n)
                                        : (mat_wants_half(w.router, n) || mat_wants_half(w.latent_down, n));
    const bool need_lat_h = use_cpu || mi < 0 || size_t(mi) >= moe_is_a8.size() || !moe_is_a8[size_t(mi)];
    const bool copy_cpu_x = use_cpu && pinned_cpu_x != nullptr;
    const bool do_lg = (layer_slot_idx >= 0) && !is_prefill && !unbanked && !assume_full_gpu &&
                       overlap_ready && layer_graphs_enabled() && !moe_dump->on() &&
                       layer_a8_dense_ws_fits(w, n) && (!full_gpu || a8_exp_ws_fits(mi, n));

    if (do_lg && full_gpu) {
        auto & lg = decode_graphs.layer_graphs[size_t(layer_slot_idx)][size_t(n - 1)];
        clear_stale_partial_slot(lg);
        if (bank) bank->det_tick();
        const auto key = DecodeGraphState::make_key(
            DecodeGraphState::kLgFullGpu | (save_verify ? DecodeGraphState::kLgSaveVerify : 0u),
            w.is_gdp ? nullptr : dsa_plan);
        const uint64_t epoch = bank->bank_gen(mi);
        auto emit_full = [&](const int * dp, const NemoChonkDsaGraphPlan * pl) {
            run_block_moe(w, pos, n, false, save_verify, dp, pl, /*assume_full_gpu=*/true, /*layer_slot_idx=*/-1);
        };
        (void)run_layer_graph(lg.pre, key, epoch,
                              [&]() { emit_full(d_pos, dsa_plan); },
                              [&]() { emit_full(nullptr, nullptr); });
        return;
    }

    const float * lat_p = (w.moe_pre_fused.p && n == 1) ? (moe_pre_out + E) : lat_buf;
    auto emit_pre = [&]() {
        nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_moe_read, w.ffn_pre_exp_norm, shortcut_buf,
                                        sc_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
        lat_p = emit_moe_route_and_latent(w, shortcut_buf, sc_h ? input_half : nullptr, n,
                                          overlap_ready, full_gpu, need_lat_h, copy_cpu_x, "shortcut route");
    };
    auto emit_mix = [&](const int * dp, const NemoChonkDsaGraphPlan * pl) {
        run_mixer(w, pos, n, save_verify, dp, pl);
        if (cfg.n_expert_shared > 0) {
            const bool sh_h = mat_wants_half(w.shared_up, n);
            nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                            sh_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
            run_2mat_ffn(w.shared_up, w.shared_down, shared_buf, n, sh_h ? input_half : nullptr);
        }
    };
    auto emit_post = [&](bool do_combine) {
        if (do_combine) {
            const bool lu_h = mat_wants_half(w.latent_up, n);
            nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                     lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
            project(w.latent_up, routed_norm_buf, lu_h ? input_half : nullptr, routed_out_buf, n);
        }
        float * ffn_total = routed_out_buf;
        if (cfg.n_expert_shared > 0) {
            common::add(shared_buf, routed_out_buf, n * H, s());
            ffn_total = shared_buf;
        }
        nemochonk_cuda::hc_write_inplace(streams_buf, ffn_total, w.hc_ffn_mix, w.hc_ffn_write, H, n, s());
    };

    if (do_lg && !full_gpu) {
        auto & lg = decode_graphs.layer_graphs[size_t(layer_slot_idx)][size_t(n - 1)];
        A8Act pre_a8{};
        const bool pre_act_a8 = moe_shared_a8_view(mi, lat_p, n, pre_a8, /*run_act=*/false);
        const auto pre_key = DecodeGraphState::make_key(
            (copy_cpu_x ? DecodeGraphState::kLgCopyCpuX : 0u) |
            (need_lat_h ? DecodeGraphState::kLgNeedLatH : 0u) |
            (save_verify ? DecodeGraphState::kLgSaveVerify : 0u),
            w.is_gdp ? nullptr : dsa_plan);
        auto emit_pre_mix = [&](const int * dp, const NemoChonkDsaGraphPlan * pl) {
            emit_pre();
            emit_mix(dp, pl);
            if (pre_act_a8) (void)moe_shared_a8_view(mi, lat_p, n, pre_a8, /*run_act=*/true);
        };
        (void)run_layer_graph(lg.pre, pre_key, 0u,
                              [&]() { emit_pre_mix(d_pos, dsa_plan); },
                              [&]() { emit_pre_mix(nullptr, nullptr); });
        (void)cudaStreamQuery(s());

        run_moe_routed_experts(w, lat_p, n, is_prefill, save_verify, overlap_ready, /*full_gpu=*/false,
                               /*skip_det_tick=*/false, /*defer_combine_post=*/true,
                               /*pre_shared_ready=*/pre_act_a8, /*cpu_x_staged=*/copy_cpu_x);

        (void)run_layer_graph(lg.post, DecodeGraphState::make_key(0u), 0u,
                              [&]() { emit_post(true); }, [&]() { emit_post(true); });
        return;
    }

    // 1. Pre-mixer shortcut readout + router + latent_down (MUST read streams_buf before mixer writes it!)
    emit_pre();
    if (moe_dump->on()) capture_moe_inputs(w, lat_p, expert_ids, route_weights, n);
    if (overlap_ready && !full_gpu && !is_prefill) (void)cudaStreamQuery(s());

    const bool trace_blk = nc_trace_on();
    const size_t tr_off = size_t(n - 1) * size_t(cfg.hc_mult) * size_t(H);  // last token's streams
    auto dev_hash = [&](const float * p, size_t count) -> unsigned long long {
        std::vector<float> h(count);
        nemochonk_check(cudaMemcpyAsync(h.data(), p, count * 4u, cudaMemcpyDeviceToHost, s()), "trace");
        synchronize();
        return (unsigned long long)trace_hash(h.data(), count * 4u);
    };
    const unsigned long long h_pre = trace_blk ? dev_hash(streams_buf + tr_off, size_t(cfg.hc_mult) * size_t(H)) : 0ull;
    // 2. Enqueue Mixer + residual write + Shared Expert on main GPU stream IMMEDIATELY
    run_mixer(w, pos, n, save_verify, d_pos, dsa_plan);
    const unsigned long long h_mix = trace_blk ? dev_hash(streams_buf + tr_off, size_t(cfg.hc_mult) * size_t(H)) : 0ull;
    if (cfg.n_expert_shared > 0) {
        const bool sh_h = mat_wants_half(w.shared_up, n);
        nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                        sh_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
        run_2mat_ffn(w.shared_up, w.shared_down, shared_buf, n, sh_h ? input_half : nullptr);
    }
    if (trace_blk) {
        std::fprintf(stderr, "NCPB mi=%d gdp=%d pos=%d n=%d pre=%016llx mix=%016llx\n", mi, int(w.is_gdp), pos, n, h_pre, h_mix);
    }

    // 3. Routed experts -> combine + RMSNorm -> latent_up
    run_moe_routed_experts(w, lat_p, n, is_prefill, save_verify, overlap_ready, full_gpu, assume_full_gpu,
                           /*defer_combine_post=*/false, /*pre_shared_ready=*/false, /*cpu_x_staged=*/copy_cpu_x);

    // 4. shared + routed -> residual write
    emit_post(false);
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


}  // namespace tqllm
