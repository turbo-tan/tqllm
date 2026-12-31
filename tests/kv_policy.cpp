// Pure CPU unit tests for table-driven Flash-Next automatic KV selection (no CUDA).
// Runs a full 4,096-case Cartesian parity sweep against the legacy pick_auto_kv_long oracle.
#include "formats/kv/kv_info.hpp"
#include "models/qwen/qwen4exp/fn_kv_select.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace tqllm;
using namespace tqllm::flashnext;

namespace {

int fails = 0;
#define CHECK(c, ...) do { \
    if (!(c)) { \
        std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__); \
        std::printf("\n"); \
        ++fails; \
    } \
} while (0)

// Legacy oracle moved out of src/models/qwen/qwen4exp/decode_rules.hpp.
enum class RefAutoKv { Bf16, Q8, Q8Q4, Bf16Host, Q8Borrow };
RefAutoKv ref_pick_auto_kv(size_t headroom, size_t need_bf16, size_t need_q8, size_t need_q8q4) {
    if (need_bf16 <= headroom) return RefAutoKv::Bf16;
    if (need_q8 <= headroom) return RefAutoKv::Q8;
    if (need_q8q4 <= headroom) return RefAutoKv::Q8Q4;
    return RefAutoKv::Bf16Host;
}
RefAutoKv ref_pick_auto_kv_long(size_t headroom, size_t need_bf16, size_t need_q8, size_t need_q8q4,
                                bool small_card, int context, bool all_experts_fit, bool banks_fit_working,
                                bool exact, size_t host_cut) {
    const RefAutoKv base = ref_pick_auto_kv(headroom, need_bf16, need_q8, need_q8q4);
    const bool host_side = (base == RefAutoKv::Q8 && need_q8 > host_cut) || (base == RefAutoKv::Q8Q4 && need_q8q4 > host_cut);
    if (host_side && !exact && !small_card && banks_fit_working && context <= 262144) return RefAutoKv::Q8Borrow;
    if (base != RefAutoKv::Bf16Host) return base;
    if (small_card && all_experts_fit && context >= 262144) return RefAutoKv::Q8Q4;
    if (exact) return RefAutoKv::Bf16Host;
    if (!small_card && banks_fit_working && context <= 262144) return RefAutoKv::Q8Borrow;
    return RefAutoKv::Q8;
}

}  // namespace

int main() {
    const KvFormatInfo bf16{"bf16", kFnBf16Codecs, KvLossKind::Lossless, {true}, {{KvModelFamily::Qwen4, true, 0}}};
    const KvFormatInfo q8{"qsa-q8", kFnQ8Codecs, KvLossKind::Measured, {true}, {{KvModelFamily::Qwen4, true, 1}}};
    const KvFormatInfo q8q4{"qsa-q8q4", kFnQ8Q4Codecs, KvLossKind::Measured, {true}, {{KvModelFamily::Qwen4, true, 2}}};
    const size_t MiB = size_t(1) << 20;
    const size_t nb = 3590 * MiB;
    const size_t n8 = 1900 * MiB;
    const size_t n4 = 1300 * MiB;

    const int contexts[] = {131072, 262144, 262145, 1048576};
    const size_t headrooms[] = {0, 1299 * MiB, 1300 * MiB, 1899 * MiB, 1900 * MiB, 3589 * MiB, 3590 * MiB, 4000 * MiB};
    const size_t host_cuts[] = {0, 1299 * MiB, 1300 * MiB, 1899 * MiB, 1900 * MiB, 3589 * MiB, 3590 * MiB, ~size_t(0)};

    const std::vector<FnAutoKvCandidate> cands = {{&q8q4, n4, true}, {&bf16, nb, true}, {&q8, n8, true}};
    size_t swept = 0;

    for (int sc = 0; sc <= 1; ++sc) {
        for (int all_fit = 0; all_fit <= 1; ++all_fit) {
            for (int bfw = 0; bfw <= 1; ++bfw) {
                for (int ex = 0; ex <= 1; ++ex) {
                    for (int ctx : contexts) {
                        for (size_t hr : headrooms) {
                            for (size_t hc : host_cuts) {
                                ++swept;
                                const RefAutoKv ref = ref_pick_auto_kv_long(
                                    hr, nb, n8, n4, sc != 0, ctx, all_fit != 0, bfw != 0, ex != 0, hc);

                                std::string exp_name = "bf16";
                                bool exp_borrow = false;
                                bool exp_disable_host = false;
                                const bool fits_any = (nb <= hr || n8 <= hr || n4 <= hr);
                                switch (ref) {
                                    case RefAutoKv::Bf16:
                                    case RefAutoKv::Bf16Host:
                                        exp_name = "bf16";
                                        break;
                                    case RefAutoKv::Q8:
                                        exp_name = "qsa-q8";
                                        exp_disable_host = (fits_any && !sc && n8 <= hc);
                                        break;
                                    case RefAutoKv::Q8Borrow:
                                        exp_name = "qsa-q8";
                                        exp_borrow = true;
                                        exp_disable_host = true;
                                        break;
                                    case RefAutoKv::Q8Q4:
                                        exp_name = "qsa-q8q4";
                                        exp_disable_host = (fits_any && !sc && n4 <= hc);
                                        break;
                                }

                                const FnAutoKvRequest req{
                                    hr, hc, sc != 0, ctx, all_fit != 0, bfw != 0, ex != 0, false, KvModelFamily::Qwen4};
                                const FnAutoKvChoice got = fn_select_auto_kv(cands, req);
                                const bool check_nohost = fits_any || (hc <= hr);
                                if (!got.info || got.info->name != exp_name || got.borrow_banks != exp_borrow ||
                                    (check_nohost && got.disable_host_kv != exp_disable_host)) {
                                    CHECK(false,
                                          "sweep sc=%d all=%d bfw=%d ex=%d ctx=%d hr=%zu hc=%zu: got (%s,b=%d,nh=%d) exp (%s,b=%d,nh=%d)",
                                          sc, all_fit, bfw, ex, ctx, hr / MiB, hc == ~size_t(0) ? 999999 : hc / MiB,
                                          got.info ? got.info->name.c_str() : "<null>", got.borrow_banks, got.disable_host_kv,
                                          exp_name.c_str(), exp_borrow, exp_disable_host);
                                    if (fails >= 16) return 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(swept == 4096, "expected 4096 swept cases, got %zu", swept);

    // exact_strict keeps lossless BF16 even when smaller lossy formats fit.
    {
        const std::vector<FnAutoKvCandidate> scands = {{&bf16, nb, true}, {&q8, n8, true}, {&q8q4, n4, true}};
        const FnAutoKvRequest req{1500 * MiB, ~size_t(0), false, 131072, true, true, true, true, KvModelFamily::Qwen4};
        const FnAutoKvChoice got = fn_select_auto_kv(scands, req);
        CHECK(got.info && got.info->name == "bf16" && !got.borrow_banks && !got.disable_host_kv,
              "exact_strict keeps bf16 even when smaller lossy formats fit");
    }

    // Toy smaller format with auto_eligible=true is picked; unmeasured tiny format is skipped.
    {
        const KvFormatInfo toy_auto{"toy-small-auto", {}, KvLossKind::Measured, {true}, {{KvModelFamily::Qwen4, true, 3}}};
        const KvFormatInfo toy_unmeasured{"toy-tiny-unmeasured", {}, KvLossKind::Unmeasured, {true}, {}};
        const std::vector<FnAutoKvCandidate> tcands = {
            {&bf16, nb, true}, {&q8, n8, true}, {&q8q4, n4, true},
            {&toy_auto, 900 * MiB, true}, {&toy_unmeasured, 500 * MiB, true},
        };
        const FnAutoKvRequest req{1000 * MiB, ~size_t(0), false, 131072, true, true, false, false, KvModelFamily::Qwen4};
        const FnAutoKvChoice got = fn_select_auto_kv(tcands, req);
        CHECK(got.info && got.info->name == "toy-small-auto" && !got.borrow_banks && got.disable_host_kv,
              "auto-KV picks smaller measured toy format and skips unmeasured format");
    }

    if (fails) {
        std::printf("kv_policy: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("kv_policy: ok (%zu sweep cases)\n", swept);
    return 0;
}
