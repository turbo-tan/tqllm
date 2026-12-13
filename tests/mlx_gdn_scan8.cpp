// Prefill GDN scan with 8 lanes per state row (gdn_scan8) against the 32-lane gdn_scan on Qwen3.8-27B shapes (16 key
// heads, 48 value heads, 128 x 128 state): output and final state agree to FP32 summation-order level (pass: rel < 1e-5),
// and the time for 48 layer calls at T 2048 (one prefill chunk).
#include "gdn.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <random>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;
namespace {
constexpr int KH = 16, VH = 48, D = 128;
mx::array random_array(std::mt19937& rng, mx::Shape shape, float lo, float hi) {
    size_t n = 1;
    for (int d : shape) n *= size_t(d);
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = u(rng);
    return mx::array(v.data(), shape, mx::float32);
}
mx::array unit_rows(const mx::array& x) {return mx::multiply(x, mx::rsqrt(mx::sum(mx::square(x), -1, true)));}
double rel(const mx::array& a, const mx::array& b) {
    auto d = mx::max(mx::abs(mx::subtract(a, b))), n = mx::max(mx::abs(b));
    mx::eval(d, n); return double(d.item<float>() / std::max(n.item<float>(), 1e-30f));
}
double ms(const std::function<void()>& f) {
    f(); double b = 1e30;
    for (int i = 0; i < 5; ++i) {auto t = std::chrono::steady_clock::now(); f(); b = std::min(b, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());}
    return b;
}
}  // namespace

int main() {
    std::mt19937 rng(9);
    bool ok = true;
    for (int t : {64, 300, 2048}) {
        auto q = unit_rows(random_array(rng, {1, t, KH, D}, -1, 1)), k = unit_rows(random_array(rng, {1, t, KH, D}, -1, 1));
        auto v = random_array(rng, {1, t, VH, D}, -1, 1), decay = random_array(rng, {1, t, VH}, 0.85f, 1.0f);
        auto beta = random_array(rng, {1, t, VH}, 0.0f, 1.0f), state = random_array(rng, {1, VH, D, D}, -0.1f, 0.1f);
        auto ref = gdn_scan(q, k, v, decay, beta, state, true), got = gdn_scan8(q, k, v, decay, beta, state);
        const double ro = rel(got.output, ref.output), rs = rel(got.state, ref.state);
        bool staged_exact = true;
        for (int rows : {16, 32}) {
            auto st = gdn_scan8_staged(q, k, v, decay, beta, state, rows);
            staged_exact = staged_exact && mx::array_equal(st.output, got.output).item<bool>() && mx::array_equal(st.state, got.state).item<bool>();
        }
        std::printf("GDN_SCAN8_STAGED T=%d equal_to_scan8=%d\n", t, int(staged_exact));
        const bool pass = ro < 1e-5 && rs < 1e-5 && staged_exact;
        std::printf("GDN_SCAN8 T=%d out rel %.2e state rel %.2e %s\n", t, ro, rs, pass ? "PASS" : "FAIL");
        ok = ok && pass;
        if (t == 2048) {
            std::vector<mx::array> layers;
            const double a = ms([&] {std::vector<mx::array> o; for (int l = 0; l < 48; ++l) {auto r = gdn_scan(q, k, v, decay, beta, state); o.push_back(r.output); o.push_back(r.state);} mx::eval(o);});
            const double b = ms([&] {std::vector<mx::array> o; for (int l = 0; l < 48; ++l) {auto r = gdn_scan8(q, k, v, decay, beta, state); o.push_back(r.output); o.push_back(r.state);} mx::eval(o);});
            std::printf("GDN_SCAN8_SPEED T=2048 48 layers: 32-lane %.1f ms, 8-lane %.1f ms -> %.2fx\n", a, b, a / b);
            for (int rows : {16, 32}) {
                const double c = ms([&] {std::vector<mx::array> o; for (int l = 0; l < 48; ++l) {auto r = gdn_scan8_staged(q, k, v, decay, beta, state, rows); o.push_back(r.output); o.push_back(r.state);} mx::eval(o);});
                std::printf("GDN_SCAN8_SPEED T=2048 48 layers: staged %d rows %.1f ms vs 8-lane %.1f ms -> %.2fx\n", rows, c, b, b / c);
            }
            auto q_bf = mx::astype(q, mx::bfloat16), k_bf = mx::astype(k, mx::bfloat16), v_bf = mx::astype(v, mx::bfloat16);
            auto state_f16 = mx::astype(state, mx::float16);
            mx::eval(q_bf, k_bf, v_bf, state_f16);
            const double d = ms([&] {std::vector<mx::array> o; for (int l = 0; l < 48; ++l) {auto r = gdn_scan8_staged_bf16(q_bf, k_bf, v_bf, decay, beta, state, 32, false); o.push_back(r.output); o.push_back(r.state);} mx::eval(o);});
            std::printf("GDN_SCAN8_SPEED T=2048 48 layers: staged_bf16 32 rows %.1f ms vs 8-lane %.1f ms -> %.2fx\n", d, b, b / d);
            const double d_sf16 = ms([&] {std::vector<mx::array> o; for (int l = 0; l < 48; ++l) {auto r = gdn_scan8_staged_bf16(q_bf, k_bf, v_bf, decay, beta, state_f16, 32, true); o.push_back(r.output); o.push_back(r.state);} mx::eval(o);});
            std::printf("GDN_SCAN8_SPEED T=2048 48 layers: staged_bf16_sf16 32 rows %.1f ms vs 8-lane %.1f ms -> %.2fx\n", d_sf16, b, b / d_sf16);
        }
    }
    for (int m : {64, 65, 300}) {
        auto q = unit_rows(random_array(rng, {1, m, KH, D}, -1, 1)), k = unit_rows(random_array(rng, {1, m, KH, D}, -1, 1));
        auto v_raw = random_array(rng, {1, m, VH, D}, -1, 1), decay = random_array(rng, {1, m, VH}, 0.85f, 1.0f);
        auto beta = random_array(rng, {1, m, VH}, 0.0f, 1.0f), state = random_array(rng, {1, VH, D, D}, -0.1f, 0.1f);
        auto v_bf = mx::astype(v_raw, mx::bfloat16);
        auto v_f32_bf = mx::astype(v_bf, mx::float32);
        auto ref_scan8 = gdn_scan8(q, k, v_f32_bf, decay, beta, state);
        for (int rows : {16, 32}) {
            auto ref_st = gdn_scan8_staged(q, k, v_f32_bf, decay, beta, state, rows);
            auto got_st = gdn_scan8_staged(q, k, v_bf, decay, beta, state, rows);
            const bool eq_st = mx::array_equal(got_st.output, ref_st.output).item<bool>() &&
                               mx::array_equal(got_st.state, ref_st.state).item<bool>();
            const bool eq_sc = mx::array_equal(got_st.output, ref_scan8.output).item<bool>() &&
                               mx::array_equal(got_st.state, ref_scan8.state).item<bool>();
            const bool pass = eq_st && eq_sc;
            std::printf("GDN_SCAN8_STAGED_V_BF16 m=%d rows=%d eq_staged=%d eq_scan8=%d %s\n",
                        m, rows, int(eq_st), int(eq_sc), pass ? "PASS" : "FAIL");
            ok = ok && pass;
        }
    }
    for (int m : {17, 64, 65, 300}) {
        auto q_bf = mx::astype(unit_rows(random_array(rng, {1, m, KH, D}, -1, 1)), mx::bfloat16);
        auto k_bf = mx::astype(unit_rows(random_array(rng, {1, m, KH, D}, -1, 1)), mx::bfloat16);
        auto v_bf = mx::astype(random_array(rng, {1, m, VH, D}, -1, 1), mx::bfloat16);
        auto decay = random_array(rng, {1, m, VH}, 0.85f, 1.0f);
        auto beta_f32 = random_array(rng, {1, m, VH}, 0.0f, 1.0f);
        auto beta_bf = mx::astype(beta_f32, mx::bfloat16);
        auto state_f32 = random_array(rng, {1, VH, D, D}, -0.1f, 0.1f);
        auto state_f16_arr = mx::astype(state_f32, mx::float16);
        auto q_f32 = mx::astype(q_bf, mx::float32);
        auto k_f32 = mx::astype(k_bf, mx::float32);
        auto v_f32 = mx::astype(v_bf, mx::float32);
        for (int rows : {16, 32}) {
            for (bool state_f16 : {false, true}) {
                for (bool beta_is_bf16 : {false, true}) {
                    for (bool with_state : {false, true}) {
                        const auto& beta_in = beta_is_bf16 ? beta_bf : beta_f32;
                        auto beta_ref = beta_is_bf16 ? mx::astype(beta_bf, mx::float32) : beta_f32;
                        std::optional<mx::array> st_opt = std::nullopt;
                        mx::array st_ref = mx::zeros({1, VH, D, D}, mx::float32);
                        if (with_state) {
                            st_opt = state_f16 ? state_f16_arr : state_f32;
                            st_ref = state_f16 ? mx::astype(state_f16_arr, mx::float32) : state_f32;
                        }
                        auto ref = gdn_scan8(q_f32, k_f32, v_f32, decay, beta_ref, st_ref);
                        auto got = gdn_scan8_staged_bf16(q_bf, k_bf, v_bf, decay, beta_in, st_opt, rows, state_f16);
                        const bool dt_ok = got.output.dtype() == mx::bfloat16 &&
                                           got.state.dtype() == (state_f16 ? mx::float16 : mx::float32);
                        const double ro = rel(mx::astype(got.output, mx::float32), ref.output);
                        const double ro_bf = rel(mx::astype(got.output, mx::float32),
                                                 mx::astype(mx::astype(ref.output, mx::bfloat16), mx::float32));
                        const double rs = rel(mx::astype(got.state, mx::float32), ref.state);
                        const bool pass = dt_ok && ro < 1e-2 && ro_bf < 5e-3 && rs < (state_f16 ? 2e-3 : 1e-5);
                        if (!pass || (m == 65 && rows == 32)) {
                            std::printf("GDN_SCAN8_STAGED_BF16 m=%d rows=%d sf16=%d bbf16=%d st=%d out_rel=%.2e bf_rel=%.2e st_rel=%.2e %s\n",
                                        m, rows, int(state_f16), int(beta_is_bf16), int(with_state), ro, ro_bf, rs, pass ? "PASS" : "FAIL");
                        }
                        ok = ok && pass;
                    }
                }
            }
        }
    }
    std::puts(ok ? "GDN_SCAN8_PASS" : "GDN_SCAN8_FAIL");
    return ok ? 0 : 1;
}
