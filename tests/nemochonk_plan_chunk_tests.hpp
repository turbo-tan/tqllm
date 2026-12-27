#pragma once
// Pure CPU checks for nemochonk_plan_budget() W=C scaling and nemochonk_super_prefill_dev_bytes() metadata accounting.
#include "nemochonk_plan.hpp"

#include <algorithm>
#include <cstdint>

namespace tqllm::nemochonk_plan_test {

template <typename CheckFn>
void check_chunk_and_super_budget(const GgufFile & g_cv2, const NemoChonkConfig & cfg, CheckFn && check) {
    // (e) nemochonk_plan_budget() must size W-dependent buffers by actual C (not capped at 4352).
    auto w_buf_bytes = [&](uint64_t w, uint64_t k) -> uint64_t {
        const uint64_t asg = nemochonk_cpu_pf_max_asg(int(w), int(k), 16);
        return w * (uint64_t(cfg.hc_mult) * uint64_t(cfg.hidden) * 4ull + 4ull * k * 4ull +
                    uint64_t(cfg.moe_latent_dim) * 2ull + k * uint64_t(cfg.moe_latent_dim) * 2ull) +
               asg * (uint64_t(cfg.moe_latent_dim) * 2ull + 4ull);
    };
    auto c_buf_bytes = [&](uint64_t c, uint64_t k, uint32_t ctx) -> uint64_t {
        const uint64_t H = uint64_t(cfg.hidden), L = uint64_t(cfg.moe_latent_dim);
        const uint64_t E = uint64_t(cfg.n_expert), F_max = uint64_t(cfg.max_ff());
        const uint64_t F_exp = uint64_t(std::max(1, cfg.max_ff_exp()));
        const uint64_t qd_g = uint64_t(cfg.gdp_n_head) * uint64_t(cfg.gdp_dk);
        const uint64_t kd_g = uint64_t(cfg.gdp_r) * qd_g;
        const uint64_t vd_g = uint64_t(cfg.gdp_r) * uint64_t(cfg.gdp_inner);
        const uint64_t gdp_b = c * (2ull * (qd_g + kd_g + vd_g) + 2ull * uint64_t(cfg.gdp_inner) +
                                    uint64_t(cfg.gdp_n_head) * uint64_t(1 + cfg.gdp_r)) * 4ull;
        const uint64_t qd_d = uint64_t(cfg.n_head) * uint64_t(cfg.head_dim);
        const uint64_t hd_d = uint64_t(cfg.head_dim), id_d = uint64_t(cfg.idx_head_dim);
        const uint64_t ih_d = uint64_t(cfg.idx_n_head);
        const uint64_t dsa_b = c * (2ull * qd_d + 2ull * hd_d + H + 2ull * id_d + ih_d * (id_d + 1ull) +
                                    uint64_t(cfg.idx_top_k)) * 4ull;
        return c * 2ull * H * 4ull +
               c * std::max({F_max, qd_d, uint64_t(2) * H}) * 4ull +
               std::max(c * F_max * 4ull, c * k * F_exp * 2ull) +
               std::min<uint64_t>(c, 32ull) * uint64_t(ctx) * 4ull +
               std::max(gdp_b, dsa_b) +
               c * (2ull * H + 2ull * L + E) * 4ull + E * c * 4ull;
    };
    auto plan_chunk = [&](const NemoChonkConfig & c, int chunk_ov) {
        return nemochonk_plan_budget(g_cv2, c, 32768u, 0, -1, /*with_mtp=*/false, /*allow_ctx_shrink=*/true,
                                     4096u, NemoChonkDenseQuant::Off, chunk_ov);
    };
    const auto p_2048 = plan_chunk(cfg, 2048);
    const auto p_4352 = plan_chunk(cfg, 4352);
    const auto p_6144 = plan_chunk(cfg, 6144);
    const auto p_6553 = plan_chunk(cfg, 6553);
    const auto p_8192 = plan_chunk(cfg, 8192);
    const uint64_t k10 = uint64_t(cfg.n_expert_used);
    check(p_6144.fixed_device_bytes - p_4352.fixed_device_bytes ==
              (c_buf_bytes(6144, k10, 32768u) - c_buf_bytes(4352, k10, 32768u)) +
                  (w_buf_bytes(6144, k10) - w_buf_bytes(4352, k10)),
          "plan_budget: chunk_override=6144 (top_k=10) sizes W-dependent buffers by C=6144");
    check(p_6553.fixed_device_bytes - p_4352.fixed_device_bytes ==
              (c_buf_bytes(6553, k10, 32768u) - c_buf_bytes(4352, k10, 32768u)) +
                  (w_buf_bytes(6553, k10) - w_buf_bytes(4352, k10)),
          "plan_budget: chunk_override=6553 (top_k=10) sizes W-dependent buffers by C=6553");
    check(p_8192.fixed_device_bytes == p_6553.fixed_device_bytes,
          "plan_budget: chunk_override=8192 (top_k=10) clamps to C=6553 identically");
    check(p_4352.fixed_device_bytes - p_2048.fixed_device_bytes ==
              (c_buf_bytes(4352, k10, 32768u) - c_buf_bytes(2048, k10, 32768u)) +
                  (w_buf_bytes(4352, k10) - w_buf_bytes(2048, k10)),
          "plan_budget: chunk_override=2048 (< 4352) shrinks W-dependent buffers to C=2048");
    NemoChonkConfig cfg_k7 = cfg;
    cfg_k7.n_expert_used = 7;
    const auto p_4352_k7 = plan_chunk(cfg_k7, 4352);
    const auto p_8192_k7 = plan_chunk(cfg_k7, 8192);
    check(p_8192_k7.fixed_device_bytes - p_4352_k7.fixed_device_bytes ==
              (c_buf_bytes(8192, 7, 32768u) - c_buf_bytes(4352, 7, 32768u)) +
                  (w_buf_bytes(8192, 7) - w_buf_bytes(4352, 7)),
          "plan_budget: chunk_override=8192 (top_k=7) sizes W-dependent buffers by C=8192");

    // (f) Super-window device budget must account for all 4 metadata sets allocated by NemoChonkSuperWork.
    constexpr int T = 1024, L = 768, K = 10, B = 5120, E = 512, C = 512;
    const uint64_t expected_meta = 4ull * (uint64_t(E) + uint64_t(E) * uint64_t(C) + 2ull * uint64_t(B)) * 4ull;
    const uint64_t expected_total =
        uint64_t(T) * (uint64_t(L) * 6ull + uint64_t(K) * 4ull) +
        uint64_t(B) * uint64_t(L) * 2ull + expected_meta + (uint64_t(4) << 20);
    check(nemochonk_super_prefill_dev_bytes(T, L, K, B, E, C) == expected_total,
          "super_prefill_dev_bytes: accounts for 4 metadata sets");
}

}  // namespace tqllm::nemochonk_plan_test
