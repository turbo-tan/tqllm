// EXL3 NemoChonk folders store the GDP wk / wv rows as (head, householder) or as (householder, head), and nothing but the
// weights says which. Each layout must give the logits of the same matrices stored plain in Mistral's order; a layout
// that cannot be decided must not load.
#include "nemochonk_test_util.hpp"

#include "cpu_x3.hpp"
#include "hf/hf_folder.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"

#include <iterator>
#include <random>
#include <stdexcept>

using namespace nemochonk_test;
using namespace tqllm;
namespace fs = std::filesystem;
using GdpRows = Exl3HfBuilder::GdpRows;

namespace {

constexpr int nh = 4, Fd = 256, L = 128, Fe = 128, E = 4;
constexpr int kGdpLayers[] = {0, 2};

struct Folder {
    Exl3HfBuilder b;
    SafeWriter w;
    fs::path dir;

    Folder(const fs::path & d, GdpRows first, GdpRows second, int heads = 2) : dir(d) {
        fs::create_directories(dir);
        b.gh = heads;
        if (heads == 1) b.gdv = 128;  // EXL3 rows come in 128s
        b.rng.state = 0x13579BDF2468ACE0ull;
        b.write_config(dir, "M-M*E", Fd, L, Fe, E, nh);
        b.add_globals(w);
        b.gdp_rows = first;
        b.add_gdp(w, 0);
        b.gdp_rows = second;
        b.add_gdp(w, 2);
        b.add_bf16(w, "layers.1.ffn_norm.weight", {uint64_t(b.D)}, 0.05f, 1.0f);
        b.add_hc(w, "layers.1.ffn_connection");
        b.add_x3(w, "layers.1.ffn.ffn.w1", Fd, b.D, 10);
        b.add_x3(w, "layers.1.ffn.ffn.w2", b.D, Fd, 10);
        b.add_dsa_moe(w, 3, nh, L, Fe, E);
        w.write(dir / "model.safetensors");
    }
};

std::vector<float> logits(const fs::path & dir) {
    const GgufFile g = gguf_open(dir.string());
    const NemoChonkConfig cfg = nemochonk_parse_config(g);
    nemochonk_validate_schema(g, cfg);
    return NemoChonkCpuRef(g, cfg).forward_sequence({3, 7, 15, 23, 31, 41});
}

// The same model with the GDP wk / wv decoded to F32 and stored in Mistral's order: nothing to detect there.
fs::path plain_twin(const Folder & f, GdpRows rows, const fs::path & dir) {
    fs::create_directories(dir);
    fs::copy_file(f.dir / "config.json", dir / "config.json");
    const HfFolder src(f.dir.string());
    SafeWriter w = f.w;
    for (int layer : kGdpLayers) {
        for (const char * m : {"wk", "wv"}) {
            const std::string mod = "layers." + std::to_string(layer) + ".attention." + m;
            const int d = m[1] == 'k' ? f.b.gdk : f.b.gdv, H = f.b.gh, R = f.b.gr, n = H * R * d;
            const auto raw = GgufFile{}.read(src.matrix(mod));  // as stored
            const size_t row = size_t(f.b.D);
            std::vector<float> stored(size_t(n) * row), mistral(stored.size());
            cpu::x3_dequant_records_f32(raw.data(), raw.size(), stored.data(), n, f.b.D, mod);
            for (int h = 0; h < H; ++h) {
                for (int r = 0; r < R; ++r) {
                    const int from = rows == GdpRows::HouseholderFirst ? r * H + h : h * R + r;
                    std::memcpy(mistral.data() + size_t((h * R + r) * d) * row, stored.data() + size_t(from * d) * row,
                                size_t(d) * row * sizeof(float));
                }
            }
            std::erase_if(w.items, [&](const SafeWriter::Entry & e) { return e.name.rfind(mod + ".", 0) == 0; });
            w.add(mod + ".weight", "F32", {uint64_t(n), uint64_t(f.b.D)}, to_f32_bytes(mistral));
        }
    }
    w.write(dir / "model.safetensors");
    return dir;
}

int fails = 0;

// false for a NaN or an infinite value too: std::max drops a NaN
bool same_logits(const std::vector<float> & want, const std::vector<float> & got, double & d, float & top) {
    d = want.size() == got.size() ? 0.0 : 1e9;
    top = 0.0f;
    for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
        if (!std::isfinite(want[i]) || !std::isfinite(got[i])) { d = INFINITY; return false; }
        d = std::max(d, double(std::fabs(want[i] - got[i])));
        top = std::max(top, std::fabs(want[i]));
    }
    return top > 0.0f && d <= 1e-4 * double(top);
}

void expect_same(const char * tag, const std::vector<float> & want, const std::vector<float> & got) {
    double d; float top;
    const bool ok = same_logits(want, got, d, top);
    std::fprintf(stderr, "%s %s: max difference %.3g, largest logit %.3g\n", ok ? "ok  " : "FAIL", tag, d, double(top));
    fails += !ok;
}

void expect_refused(const char * tag, const fs::path & dir, const char * text) {
    std::string msg = "(loaded)";
    try { (void)gguf_open(dir.string()); } catch (const std::runtime_error & e) { msg = e.what(); }
    const bool ok = msg.find(text) != std::string::npos;
    std::fprintf(stderr, "%s %s: %s\n", ok ? "ok  " : "FAIL", tag, msg.c_str());
    fails += !ok;
}

std::string read_text(const fs::path & p) {
    std::ifstream in(p);
    return {std::istreambuf_iterator<char>(in), {}};
}

void set_tensor(Folder & f, const std::string & name, std::vector<char> bytes) {
    for (auto & e : f.w.items) if (e.name == name) { CHECK(e.bytes.size() == bytes.size()); e.bytes = std::move(bytes); return; }
    CHECK(false);
}

// Layer 0 with the given wk row scales and convolution row sizes.
void set_wk_sizes(Folder & f, const std::vector<float> & svh, const std::vector<float> & conv) {
    std::vector<float> taps(conv.size() * size_t(f.b.ck), 0.0f);
    for (size_t i = 0; i < conv.size(); ++i) taps[i * size_t(f.b.ck)] = conv[i];
    set_tensor(f, "layers.0.attention.wk.svh", to_f16_bytes(svh));
    set_tensor(f, "layers.0.attention.k_conv1d.weight", to_f32_bytes(taps));
    f.w.write(f.dir / "model.safetensors");
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("tqllm_gdp_order_" + std::to_string(std::random_device{}()));
    const auto hf = GdpRows::HeadFirst, hhf = GdpRows::HouseholderFirst, none = GdpRows::Unrelated;

    const Folder a(dir / "head_first", hf, hf);
    const auto a_plain = logits(plain_twin(a, hf, dir / "head_first_plain"));
    expect_same("wk / wv stored (head, householder)", a_plain, logits(a.dir));
    CHECK(gguf_open(a.dir.string()).num("nemochonk.ssm.v_hr_order", 0.0) == 1.0);  // the layout read since 3.7: unchanged

    const Folder b(dir / "householder_first", hhf, hhf);
    const auto b_plain = logits(plain_twin(b, hhf, dir / "householder_first_plain"));
    expect_same("wk / wv stored (householder, head)", b_plain, logits(b.dir));

    expect_refused("scales match neither order", Folder(dir / "unrelated", none, none).dir, "cannot tell the row order");
    expect_refused("two orders in one folder", Folder(dir / "two_orders", hf, hhf).dir, "another row order");

    // Weights that say nothing about the order: no spread in the scales, or two rows only (they always correlate at +-1).
    {
        Folder f(dir / "no_spread", hf, hf);
        const size_t d = size_t(f.b.gdk), rows = size_t(f.b.gh * f.b.gr) * d;
        // Equal scales, and convolution rows equal but for one block. With the smallest differences rounding alone gave
        // correlations of 0.8 to 3.
        struct Case { float size, more; size_t block; };
        for (const Case & c : {Case{2.0f, 2e-7f, 2}, Case{2.0f, 2e-7f, 3}, Case{5.0f, 2e-7f, 2}, Case{5.0f, 2e-7f, 3}, Case{0.7f, 2.0f, 1}}) {
            std::vector<float> svh(rows, 0.125f), conv(rows, c.size);
            for (size_t i = 0; i < d; ++i) conv[c.block * d + i] = c.size * (1.0f + c.more);
            set_wk_sizes(f, svh, conv);
            char tag[96];
            std::snprintf(tag, sizeof(tag), "equal scales, convolution %g, block %d larger by %g", double(c.size), int(c.block), double(c.more));
            expect_refused(tag, f.dir, "cannot tell the row order");
        }
        std::vector<float> svh(rows, 0.0f), conv(rows, 1.0f);
        svh[0] = 0.5f; svh[d] = 1.0f;       // the first row of (head 0, householder 0) and of (0, 1)
        conv[d] = 2.0f; conv[size_t(f.b.gr) * d] = 0.5f;  // (0, 1) larger; (1, 0), which the other order puts there, smaller
        set_wk_sizes(f, svh, conv);
        expect_refused("two rows left", f.dir, "cannot tell the row order");
    }

    // One head: both orders are the same, so scales that match in neither are no reason to refuse.
    const Folder one(dir / "one_head", none, none, 1);
    std::string why;
    try { expect_same("one head", logits(plain_twin(one, hf, dir / "one_head_plain")), logits(one.dir)); }
    catch (const std::exception & e) { why = e.what(); }
    if (!why.empty()) { std::fprintf(stderr, "FAIL one head: %s\n", why.c_str()); ++fails; }

    // The flag that says the convolutions are reordered too, at the top level or in text_config of a multimodal config
    const Folder c(dir / "flag", hf, hf);
    const std::string cfg = read_text(c.dir / "config.json"), body = cfg.substr(cfg.find('{') + 1);
    const auto config = [&](const std::string & top, const std::string & text) {
        const auto flag = [](const std::string & v) { return v.empty() ? v : "\"nemochonk_gdp_reordered\": " + v + ","; };
        const std::string inner = text == "-" ? "" : "\"text_config\": {" + flag(text) + body + ",";
        std::ofstream(c.dir / "config.json") << "{" << flag(top) << inner << body;
    };
    const char * unsupported = "nemochonk_gdp_reordered = true";
    config("true", "-"); expect_refused("flag: true", c.dir, unsupported);
    config("1", "-"); expect_refused("flag: 1", c.dir, unsupported);
    config("true", ""); expect_refused("flag: true at the top level of a multimodal config", c.dir, unsupported);
    config("1", ""); expect_refused("flag: 1 at the top level of a multimodal config", c.dir, unsupported);
    config("", "true"); expect_refused("flag: true in text_config", c.dir, unsupported);
    config("true", "false"); expect_refused("flag: true and false", c.dir, "with different values");
    config("\"yes\"", "-"); expect_refused("flag: a text", c.dir, "must be true, false, 1 or 0");
    config("false", "0"); expect_same("flag: false and 0", a_plain, logits(c.dir));

    // The comparison itself
    auto bad = a_plain;
    bad[bad.size() / 2] = NAN;
    double d; float top;
    const bool caught = !same_logits(a_plain, bad, d, top) && !same_logits(bad, a_plain, d, top);
    std::fprintf(stderr, "%s a NaN among the logits is a difference\n", caught ? "ok  " : "FAIL");
    fails += !caught;

    fs::remove_all(dir);
    std::fprintf(stderr, "%s\n", fails ? "nemochonk-gdp-order: FAILED" : "nemochonk-gdp-order: OK");
    return fails ? 1 : 0;
}
