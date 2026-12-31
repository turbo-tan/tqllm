// Contract test for Flash-Next KV codec validation: toy formats smaller than BF16, rotated formats sharing byte size
// with raw qsa-q8, and unsupported raw formats must all be refused at load, kernel dispatch, state save/restore, and
// MongrelKV capabilities/injection, and -ctk/-ctv must obey the exact same refusal rules as --kv.
#include "fn_kv_format.hpp"
#include "tqllm/options.hpp"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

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

// Toy format that intentionally omits codecs() so KvFormat's default implementation is exercised.
struct ToyDefaultKv final : KvFormat {
    std::string nm;
    size_t row_bytes_per_head;
    explicit ToyDefaultKv(std::string n, size_t rb) : nm(std::move(n)), row_bytes_per_head(rb) {}
    const char * name() const override { return nm.c_str(); }
    bool selected_ok() const override { return true; }
    size_t key_bytes(int64_t ctx, int kvh, int) const override { return size_t(ctx) * kvh * row_bytes_per_head; }
    size_t value_bytes(int64_t ctx, int kvh, int) const override { return size_t(ctx) * kvh * row_bytes_per_head; }
    void write_and_attend(const KvStep &) const override {}
};

struct ToyKv final : KvFormat {
    std::string nm;
    size_t row_bytes_per_head;
    KvCodecs c;
    bool sel_ok;
    ToyKv(std::string n, size_t rb, KvCodecs cs, bool sel = true)
        : nm(std::move(n)), row_bytes_per_head(rb), c(cs), sel_ok(sel) {}
    const char * name() const override { return nm.c_str(); }
    bool selected_ok() const override { return sel_ok; }
    KvCodecs codecs() const override { return c; }
    size_t key_bytes(int64_t ctx, int kvh, int) const override { return size_t(ctx) * kvh * row_bytes_per_head; }
    size_t value_bytes(int64_t ctx, int kvh, int) const override { return size_t(ctx) * kvh * row_bytes_per_head; }
    void write_and_attend(const KvStep &) const override {}
};

template <typename Fn>
bool throws_with(Fn && fn, const std::string & needle, const std::string & msg_needle = {}) {
    try {
        fn();
        return false;
    } catch (const std::exception & e) {
        const std::string what = e.what();
        return what.find(needle) != std::string::npos &&
               (msg_needle.empty() || what.find(msg_needle) != std::string::npos);
    }
}

EngineOptions parse_opts(std::initializer_list<const char *> args) {
    std::vector<std::string> storage{"tqserve"};
    for (const char * a : args) storage.emplace_back(a);
    std::vector<char *> argv;
    for (auto & s : storage) argv.push_back(s.data());
    EngineOptions o;
    for (int i = 1; i < int(argv.size()); ++i)
        if (!tqllm::parse_engine_option(int(argv.size()), argv.data(), i, o))
            throw std::invalid_argument("not an engine option: " + storage[size_t(i)]);
    return o;
}

struct ToyInfoKv final : KvFormat {
    KvFormatInfo desc;
    size_t row_bytes_per_head;
    ToyInfoKv(KvFormatInfo d, size_t rb) : desc(std::move(d)), row_bytes_per_head(rb) {}
    const char * name() const override { return desc.name.c_str(); }
    KvCodecs codecs() const override { return desc.codecs; }
    KvFormatInfo info() const override { return desc; }
    bool selected_ok() const override { return desc.caps.selected; }
    size_t key_bytes(int64_t ctx, int kvh, int) const override { return size_t(ctx) * kvh * row_bytes_per_head; }
    size_t value_bytes(int64_t ctx, int kvh, int) const override { return size_t(ctx) * kvh * row_bytes_per_head; }
    void write_and_attend(const KvStep &) const override {}
};

void check_toy_refused(const char * name, size_t expected_row_bytes) {
    const KvFormat * f = kv_format(name);
    CHECK(f->selected_ok(), "%s: test setup expects selected_ok() == true", name);
    CHECK(f->key_bytes(1, 1, 256) == expected_row_bytes, "%s: unexpected row bytes", name);
    const char * const codec_msg = "is not supported by Flash-Next KV kernels";
    CHECK(throws_with([&] { (void)fn_resolve_kv_format(name); }, name, codec_msg),
          "%s: load validation must throw codec refusal naming format", name);
    CHECK(throws_with([&] { (void)fn_require_kv_kinds(*f); }, name, codec_msg),
          "%s: kernel dispatch must throw codec refusal naming format instead of falling back to BF16", name);
    const std::string io_err = fn_state_io_kv_error(*f);
    CHECK(!io_err.empty() && io_err.find(name) != std::string::npos && io_err.find(codec_msg) != std::string::npos,
          "%s: state save/restore error must report codec refusal naming format (got '%s')", name, io_err.c_str());
    const std::string mk_err = fn_mongrel_kv_error(*f);
    CHECK(!mk_err.empty() && mk_err.find(name) != std::string::npos,
          "%s: MongrelKV error must be non-empty and name format (got '%s')", name, mk_err.c_str());
}

}  // namespace

int main() {
    // toy-small omits codecs() override (exercises KvFormat::codecs() default -> Unknown) and is smaller than BF16.
    register_kv_format("toy-small", std::make_unique<ToyDefaultKv>("toy-small", 128));
    // Register the -ctk/-ctv composite pair so it reaches codec validation instead of unknown-format lookup.
    register_kv_format("toy-small/toy-small", std::make_unique<ToyDefaultKv>("toy-small/toy-small", 128));
    // toy-rot-q8 matches qsa-q8 row bytes (272 B/head) but carries rotated codec/basis.
    register_kv_format("toy-rot-q8", std::make_unique<ToyKv>(
        "toy-rot-q8", 272, KvCodecs{{KvCodecId::RotQ8, KvBasis::Wht32}, {KvCodecId::RotQ8, KvBasis::Wht32}}, true));
    // toy-raw-q4 is smaller than BF16 (144 B/head) with unrotated Q4 on both sides (unsupported by Flash-Next).
    register_kv_format("toy-raw-q4", std::make_unique<ToyKv>(
        "toy-raw-q4", 144, KvCodecs{{KvCodecId::RawQ4, KvBasis::Raw}, {KvCodecId::RawQ4, KvBasis::Raw}}, true));

    const KvFormat * bf16 = kv_format("bf16");
    const size_t bf16_row = bf16->key_bytes(1, 1, 256);
    CHECK(kv_format("toy-small")->key_bytes(1, 1, 256) < bf16_row, "toy-small must be smaller than BF16");
    CHECK(kv_format("toy-rot-q8")->key_bytes(1, 1, 256) == kv_format("qsa-q8")->key_bytes(1, 1, 256),
          "toy-rot-q8 must match qsa-q8 byte size");
    CHECK(kv_format("toy-raw-q4")->key_bytes(1, 1, 256) < bf16_row, "toy-raw-q4 must be smaller than BF16");

    check_toy_refused("toy-small", 128);
    check_toy_refused("toy-small/toy-small", 128);
    check_toy_refused("toy-rot-q8", 272);
    check_toy_refused("toy-raw-q4", 144);

    // Built-in formats: bf16, qsa-q8, qsa-q8q4 pass load/dispatch/state_io; only bf16 passes MongrelKV.
    CHECK(fn_resolve_kv_format("bf16") == bf16, "bf16 resolves");
    const FnKvKinds k_bf16 = fn_require_kv_kinds(*bf16);
    CHECK(!k_bf16.quant && k_bf16.k == tqllm_cuda::QsaKvKind::Bf16 && k_bf16.v == tqllm_cuda::QsaKvKind::Bf16, "bf16 kinds");
    CHECK(fn_state_io_kv_error(*bf16).empty() && fn_mongrel_kv_error(*bf16).empty(), "bf16 state IO + MongrelKV ok");
    CHECK(fn_kv_state_layout_tag(bf16->name(), bf16->codecs()) == "bf16", "bf16 state_layout tag");

    const KvFormat * q8 = kv_format("qsa-q8");
    const KvFormat * q8q4 = kv_format("qsa-q8q4");
    CHECK(fn_resolve_kv_format("qsa-q8") == q8 && fn_resolve_kv_format("qsa-q8q4") == q8q4, "qsa-q8/qsa-q8q4 resolve");
    const FnKvKinds k_q8 = fn_require_kv_kinds(*q8);
    const FnKvKinds k_q8q4 = fn_require_kv_kinds(*q8q4);
    CHECK(k_q8.quant && k_q8.k == tqllm_cuda::QsaKvKind::Q8 && k_q8.v == tqllm_cuda::QsaKvKind::Q8, "qsa-q8 kinds");
    CHECK(k_q8q4.quant && k_q8q4.k == tqllm_cuda::QsaKvKind::Q8 && k_q8q4.v == tqllm_cuda::QsaKvKind::Q4, "qsa-q8q4 kinds");
    CHECK(fn_state_io_kv_error(*q8).empty() && fn_state_io_kv_error(*q8q4).empty(), "qsa-q8/qsa-q8q4 state IO ok");
    CHECK(!fn_mongrel_kv_error(*q8).empty() && !fn_mongrel_kv_error(*q8q4).empty(), "qsa-q8/qsa-q8q4 refuse MongrelKV");
    const std::string tag_q8 = fn_kv_state_layout_tag(q8->name(), q8->codecs());
    const std::string tag_q8q4 = fn_kv_state_layout_tag(q8q4->name(), q8q4->codecs());
    CHECK(tag_q8 != "bf16" && tag_q8q4 != "bf16" && tag_q8 != tag_q8q4, "distinct non-bf16 state_layout tags");

    // Rotated q8/q8 is distinct from raw qsa-q8 and refused when passed directly.
    const KvFormat * rot_q8 = kv_format("q8/q8");
    CHECK(rot_q8->codecs() != q8->codecs(), "q8/q8 and qsa-q8 codecs must differ");
    CHECK(throws_with([&] { (void)fn_require_kv_kinds(*rot_q8); }, "q8/q8"), "q8/q8 refused directly");

    // -ctk/-ctv obeys the exact same acceptance/refusal rules as --kv.
    auto opt_kv = [](std::initializer_list<const char *> args) {
        const auto o = parse_opts(args);
        return fn_resolve_kv_option(o.kv, o.cache_k, o.cache_v, o.kv_format());
    };
    CHECK(opt_kv({}).empty(), "no kv flags keeps auto choice");
    CHECK(opt_kv({"-ctk", "q8_0", "-ctv", "q8_0"}) == "qsa-q8", "-ctk q8_0 -ctv q8_0 -> qsa-q8");
    CHECK(opt_kv({"-ctk", "q8_0"}) == "qsa-q8", "-ctk q8_0 -> qsa-q8");
    CHECK(opt_kv({"--kv", "q8"}) == "qsa-q8", "--kv q8 -> qsa-q8");
    CHECK(opt_kv({"--kv", "q8/q8"}) == "qsa-q8", "--kv q8/q8 -> qsa-q8");
    CHECK(opt_kv({"--kv", "qsa-q8"}) == "qsa-q8", "--kv qsa-q8 -> qsa-q8");
    CHECK(opt_kv({"-ctk", "q8_0", "-ctv", "q4_0"}) == "qsa-q8q4", "-ctk q8_0 -ctv q4_0 -> qsa-q8q4");
    CHECK(opt_kv({"--kv", "q8/q4"}) == "qsa-q8q4", "--kv q8/q4 -> qsa-q8q4");
    CHECK(opt_kv({"--kv", "qsa-q8q4"}) == "qsa-q8q4", "--kv qsa-q8q4 -> qsa-q8q4");
    CHECK(opt_kv({"-ctk", "f16", "-ctv", "f16"}) == "bf16", "-ctk f16 -ctv f16 -> bf16");
    CHECK(opt_kv({"--kv", "bf16"}) == "bf16", "--kv bf16 -> bf16");
    CHECK(opt_kv({"--kv", "f16"}) == "bf16", "--kv f16 -> bf16");

    const char * const no_sel_msg = "has no selected-position attention";
    const char * const codec_msg = "is not supported by Flash-Next KV kernels";
    CHECK(throws_with([&] { (void)opt_kv({"-ctk", "tq3", "-ctv", "tq3"}); }, "tq3", no_sel_msg), "-ctk/-ctv tq3 refused");
    CHECK(throws_with([&] { (void)opt_kv({"-ctk", "q4_0", "-ctv", "q4_0"}); }, "q4/q4", no_sel_msg), "-ctk/-ctv q4_0 refused");
    CHECK(throws_with([&] { (void)opt_kv({"-ctk", "toy-small", "-ctv", "toy-small"}); }, "toy-small/toy-small", codec_msg),
          "-ctk/-ctv toy-small refused by codec check (not unknown format)");
    CHECK(throws_with([&] { (void)opt_kv({"--kv", "tq3"}); }, "tq3", no_sel_msg), "--kv tq3 refused");
    CHECK(throws_with([&] { (void)opt_kv({"--kv", "q4/q4"}); }, "q4/q4", no_sel_msg), "--kv q4/q4 refused");
    CHECK(throws_with([&] { (void)opt_kv({"--kv", "toy-small"}); }, "toy-small", codec_msg),
          "--kv toy-small refused by codec check");

    // Minimal descriptor checks across all built-in registered formats.
    size_t builtin_count = 0;
    size_t auto_eligible_count = 0;
    for (const KvFormat * f : kv_formats()) {
        const std::string nm = f->name();
        if (nm.rfind("toy-", 0) == 0) continue;
        ++builtin_count;
        const KvFormatInfo d = f->info();
        CHECK(!d.name.empty() && d.name == nm, "%s: info.name matches name()", nm.c_str());
        CHECK(d.codecs == f->codecs(), "%s: info.codecs matches codecs()", nm.c_str());
        CHECK(d.caps.selected == f->selected_ok(), "%s: info.caps.selected matches selected_ok()", nm.c_str());
        if (const KvQualityRow * q = d.quality_for(KvModelFamily::Qwen4); q && q->auto_eligible) {
            ++auto_eligible_count;
            CHECK(nm == "bf16" || nm == "qsa-q8" || nm == "qsa-q8q4",
                  "%s: unexpected built-in Qwen4 auto_eligible format", nm.c_str());
        }
    }
    CHECK(builtin_count >= 5 && auto_eligible_count == 3,
          "expected >= 5 built-in formats and exactly 3 Qwen4 auto_eligible (got %zu, %zu)",
          builtin_count, auto_eligible_count);
    auto check_rank = [&](const char * nm, KvLossKind kind, int rank) {
        const KvFormatInfo d = kv_format(nm)->info();
        const KvQualityRow * q = d.quality_for(KvModelFamily::Qwen4);
        CHECK(d.loss == kind && q && q->auto_eligible && q->loss_rank == rank,
              "%s: expected loss=%d auto_eligible=1 loss_rank=%d", nm, int(kind), rank);
    };
    check_rank("bf16", KvLossKind::Lossless, 0);
    check_rank("qsa-q8", KvLossKind::Measured, 1);
    check_rank("qsa-q8q4", KvLossKind::Measured, 2);

    // Live registry auto-selection: measured smaller toy format wins without editing loader; unmeasured is skipped.
    {
        const KvFormatInfo small_info{"toy-auto-small",
                                      {{KvCodecId::RawQ4, KvBasis::Raw}, {KvCodecId::RawQ4, KvBasis::Raw}},
                                      KvLossKind::Measured, {true}, {{KvModelFamily::Qwen4, true, 3}}};
        register_kv_format("toy-auto-small", std::make_unique<ToyInfoKv>(small_info, 128));

        const KvFormatInfo tiny_info{"toy-unmeasured-tiny",
                                     {{KvCodecId::RawQ4, KvBasis::Raw}, {KvCodecId::RawQ4, KvBasis::Raw}},
                                     KvLossKind::Unmeasured, {true}, {}};
        register_kv_format("toy-unmeasured-tiny", std::make_unique<ToyInfoKv>(tiny_info, 64));

        const size_t MiB = size_t(1) << 20;
        auto need_of = [](const KvFormat * kf) {
            return size_t(131072) * (kf->key_bytes(1, 2, 256) + kf->value_bytes(1, 2, 256));
        };
        const FnAutoKvRequest req{90 * MiB, ~size_t(0), false, 131072, true, true, false, false, KvModelFamily::Qwen4};
        const auto def_pick = fn_select_auto_kv_from_registry(req, need_of);
        CHECK(def_pick.format == q8, "default support predicate ignores toy-auto-small and borrows qsa-q8");

        auto allow_toys = [](const KvFormat & kf) {
            const std::string n = kf.name();
            return (kf.selected_ok() && fn_kv_codecs_supported(kf.codecs())) ||
                   n == "toy-auto-small" || n == "toy-unmeasured-tiny";
        };
        const auto toy_pick = fn_select_auto_kv_from_registry(req, need_of, allow_toys);
        CHECK(toy_pick.format && std::string(toy_pick.format->name()) == "toy-auto-small" &&
              !toy_pick.borrow_banks && toy_pick.disable_host_kv,
              "registry auto-KV picks toy-auto-small automatically without editing loader");
    }

    std::printf("fn_kv_codecs: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
