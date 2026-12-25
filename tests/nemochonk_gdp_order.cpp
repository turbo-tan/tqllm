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

    Folder(const fs::path & d, GdpRows first, GdpRows second) : dir(d) {
        fs::create_directories(dir);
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

void expect_same(const char * tag, const std::vector<float> & want, const std::vector<float> & got) {
    double d = want.size() == got.size() ? 0.0 : 1e9;
    float top = 0.0f;
    for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
        d = std::max(d, double(std::fabs(want[i] - got[i])));
        top = std::max(top, std::fabs(want[i]));
    }
    const bool ok = top > 0.0f && d <= 1e-4 * double(top);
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

    const Folder c(dir / "flag", hf, hf);
    std::string cfg;
    {
        std::ifstream in(c.dir / "config.json");
        cfg.assign(std::istreambuf_iterator<char>(in), {});
    }
    std::ofstream(c.dir / "config.json") << "{ \"nemochonk_gdp_reordered\": true," << cfg.substr(cfg.find('{') + 1);
    expect_refused("convolutions reordered too", c.dir, "nemochonk_gdp_reordered");

    fs::remove_all(dir);
    std::fprintf(stderr, "%s\n", fails ? "nemochonk-gdp-order: FAILED" : "nemochonk-gdp-order: OK");
    return fails ? 1 : 0;
}
