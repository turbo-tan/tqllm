// Muse-Glimmer-1.5 on MLX: a prompt read in chunks must give the logits of the same tokens fed one at a time, also when
// a chunk and the window before it do not fit in the sliding-window K/V ring together (window + 64 slots).
// Synthetic HF folder: 1 sliding + 1 global layer, window 64, so prompts of a few hundred tokens wrap the ring.
#include "engine_muse15_mlx.hpp"
#include "hf_test_util.hpp"
#include "muse15_mlx.hpp"
#include "os_file.hpp"
#include "tqllm/options.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace mx = mlx::core;
namespace fs = std::filesystem;
using tqllm::mlx_backend::MuseGlimmer15;

namespace {

constexpr int kWindow = 64, kRing = kWindow + 64, kVocab = 64;
// Largest relative RMS error of one row's logits. Chunks and single tokens run different BF16 matmul kernels: chunks that
// never wrap the ring measure up to 0.045 (M5 Pro); one lost key is 0.67.
constexpr float kTol = 0.1f;

using Row = std::vector<float>;
int failures = 0;

void write_model(const fs::path& dir) {
    using namespace tqllm_test;
    const uint64_t H = 128, I = 256, NH = 4, NKV = 2, HD = 128, V = kVocab;
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << R"({"architectures": ["MuseGlimmerForConditionalGeneration"], "text_config": {
        "num_hidden_layers": 2, "vocab_size": )" << V << R"(, "max_position_embeddings": 8192, "hidden_size": 128,
        "intermediate_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128,
        "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "sliding_window": )" << kWindow << R"(,
        "layer_types": ["sliding_attention", "full_attention"],
        "layer_rope_theta": {"sliding_attention": 500000.0, "full_attention": 0},
        "qk_scale_factor": 3.87, "output_multiplier": 0.5, "final_logit_softcapping": 20.0}})";
    std::map<std::string, SafetensorEntry> ts;
    uint32_t seed = 1;
    auto mat = [&](const std::string& name, uint64_t rows, uint64_t cols) {
        ts[name] = {"BF16", {rows, cols}, bf16_rand_bytes(size_t(rows * cols), seed++, 0.15f)};
    };
    auto norm = [&](const std::string& name, float value) {
        ts[name] = {"BF16", {H}, bf16_bytes(std::vector<float>(size_t(H), value))};
    };
    const std::string P = "model.language_model.";
    mat(P + "embed_tokens.weight", V, H);
    norm(P + "norm.weight", 1.0f);
    mat("lm_head.weight", V, H);
    for (int l = 0; l < 2; ++l) {
        const std::string s = P + "layers." + std::to_string(l) + ".";
        norm(s + "input_layernorm.weight", 0.0f);
        norm(s + "post_attention_layernorm.weight", 0.0f);
        norm(s + "pre_feedforward_layernorm.weight", 0.0f);
        norm(s + "post_feedforward_layernorm.weight", -0.5f);
        mat(s + "self_attn.q_proj.weight", NH * HD, H);
        mat(s + "self_attn.k_proj.weight", NKV * HD, H);
        mat(s + "self_attn.v_proj.weight", NKV * HD, H);
        mat(s + "self_attn.gate_proj.weight", NH * HD, H);
        mat(s + "self_attn.o_proj.weight", H, NH * HD);
        mat(s + "mlp.gate_proj.weight", I, H);
        mat(s + "mlp.up_proj.weight", I, H);
        mat(s + "mlp.down_proj.weight", H, I);
    }
    write_safetensors(dir / "model.safetensors", ts);
}

std::vector<uint32_t> make_tokens(int n) {
    std::vector<uint32_t> out(static_cast<size_t>(n));
    uint32_t x = 2463534242u;
    for (auto& t : out) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        t = (x >> 8) % uint32_t(kVocab);
    }
    return out;
}

std::vector<Row> run(MuseGlimmer15& m, const std::vector<uint32_t>& tokens, int from, int to, bool all) {
    auto lg = mx::astype(m.forward({tokens.begin() + from, tokens.begin() + to}, all).first, mx::float32);
    lg = mx::contiguous(lg);
    mx::eval(lg);
    std::vector<Row> rows;
    for (int r = 0; r < lg.shape(0); ++r) rows.emplace_back(lg.data<float>() + r * kVocab, lg.data<float>() + (r + 1) * kVocab);
    return rows;
}

int argmax(const Row& r) { return int(std::max_element(r.begin(), r.end()) - r.begin()); }

// Two logits closer than this are a tie: each may move by the tolerance (in units of the row's RMS).
float tie_gap(const Row& r) {
    double mag = 0;
    for (float x : r) mag += double(x) * double(x);
    return 2 * kTol * float(std::sqrt(mag / double(r.size())));
}

struct Diff {
    float worst = 0;
    int rows = 0, argmax_bad = 0, ties = 0, first_bad = -1;
};

// `got` holds the last rows of a step that ended at position `end`; ref[p] = logits after token p, one token at a time.
void compare(Diff& d, const std::vector<Row>& got, const std::vector<Row>& ref, int end) {
    for (size_t r = 0; r < got.size(); ++r) {
        const int p = end - int(got.size()) + int(r);
        const Row& a = got[r];
        const Row& b = ref[size_t(p)];
        double err = 0, mag = 0;
        for (size_t i = 0; i < b.size(); ++i) {
            err += double(a[i] - b[i]) * double(a[i] - b[i]);
            mag += double(b[i]) * double(b[i]);
        }
        const float rel = float(std::sqrt(err / (mag + 1e-30)));
        const bool bad_max = argmax(a) != argmax(b) && b[size_t(argmax(b))] - b[size_t(argmax(a))] > tie_gap(b);
        d.argmax_bad += bad_max;
        d.ties += argmax(a) != argmax(b) && !bad_max;
        if ((bad_max || !(rel <= kTol)) && d.first_bad < 0) d.first_bad = p;
        d.worst = std::isfinite(rel) ? std::max(d.worst, rel) : INFINITY;
        ++d.rows;
    }
}

// Reads [0, stops[0]), [stops[0], stops[1]) ... in chunks of `chunk`; after each stop decodes 4 tokens one at a time
// (the next stop resumes there, at any ring offset). `rollback`: then an 8-row verify step whose last 5 rows are dropped.
void check(const std::string& name, MuseGlimmer15& m, const std::vector<uint32_t>& tokens, const std::vector<Row>& ref,
           const std::vector<int>& stops, int chunk, bool all, bool rollback = false) {
    Diff d;
    std::string error;
    m.reset();
    try {
        for (int stop : stops) {
            while (m.position() < stop) {
                const int from = m.position(), to = std::min(stop, from + chunk);
                compare(d, run(m, tokens, from, to, all), ref, to);
            }
            for (int i = 0; i < 4 && m.position() < m.context(); ++i) {
                const int from = m.position();
                compare(d, run(m, tokens, from, from + 1, false), ref, from + 1);
            }
            if (rollback) {
                const int from = m.position();
                compare(d, run(m, tokens, from, from + 8, true), ref, from + 8);
                m.truncate_kv(from + 3);
            }
        }
    } catch (const std::exception& e) {
        error = e.what();
    }
    const bool ok = error.empty() && d.worst <= kTol && d.argmax_bad == 0;
    failures += !ok;
    std::printf("%s %-34s rows %4d worst rel rms %.4f wrong argmax %d ties %d", ok ? "ok  " : "FAIL", name.c_str(),
                d.rows, d.worst, d.argmax_bad, d.ties);
    if (d.first_bad >= 0) std::printf(" first bad position %d", d.first_bad);
    if (!error.empty()) std::printf(" threw: %s", error.c_str());
    std::printf("\n");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    mx::set_default_device(mx::Device::gpu);
    const fs::path dir = fs::temp_directory_path() / ("tqllm_muse15_window_" + std::to_string(tqllm::os::process_id()));
    write_model(dir);
    try {
        const int total = 700;
        const auto tokens = make_tokens(total);
        MuseGlimmer15 m(dir.string(), 1024);
        std::vector<Row> ref;
        for (int p = 0; p < total; ++p) ref.push_back(run(m, tokens, p, p + 1, false)[0]);

        // prompt lengths below the window, at it, at and just past the ring, several windows long; chunks that fit beside
        // the window in the ring (<= 65 rows), that do not, and that are longer than the ring
        for (int chunk : {32, 65, 66, 100, kRing, 300}) {
            for (int len : {kWindow - 10, kWindow, kRing, kRing + 1, kRing + 70, 5 * kWindow + 7, 640}) {
                check("prompt " + std::to_string(len) + " chunk " + std::to_string(chunk), m, tokens, ref, {len}, chunk, chunk > 16);
            }
        }
        check("prompt 640 chunk 8, last row", m, tokens, ref, {640}, 8, false);
        check("prompt 640 chunk 100, last row", m, tokens, ref, {640}, 100, false);
        check("resume mid-ring, chunk 100", m, tokens, ref, {90, 250, 333, 610}, 100, true);
        check("resume mid-ring, chunk 300", m, tokens, ref, {150, 480, 650}, 300, true);
        check("resume after rollback, chunk 100", m, tokens, ref, {200, 330, 500}, 100, true, true);

        // a context smaller than the window: the ring never wraps
        MuseGlimmer15 small(dir.string(), 48);
        check("context 48, prompt 40 chunk 100", small, tokens, ref, {40}, 100, true);
        check("context 48, filled", small, tokens, ref, {20, 48}, 100, true);

        // the engine's own prefill (1024-token chunks) against one token at a time, greedy
        const auto prompt = make_tokens(2500);
        auto engine = tqllm::make_mlx_muse15_engine(dir.string(), "", 4096, 1, tqllm::EngineOptions{});
        engine->set_ignore_eos(true);
        MuseGlimmer15 one(dir.string(), 4096);
        std::vector<uint32_t> got;
        std::string error;
        try {
            got = engine->generate_spec(prompt, 8, 0, nullptr);
        } catch (const std::exception& e) {
            error = e.what();
        }
        Row row;
        for (int p = 0; p < int(prompt.size()); ++p) row = run(one, prompt, p, p + 1, false)[0];
        int good = 0;
        for (int i = 0; i < int(got.size()); ++i) {
            good += row[size_t(argmax(row))] - row[got[size_t(i)]] <= tie_gap(row);
            row = run(one, got, i, i + 1, false)[0];
        }
        const bool ok = error.empty() && good == 8;
        failures += !ok;
        std::printf("%s engine, prompt %zu: %d of 8 greedy tokens right%s%s\n", ok ? "ok  " : "FAIL", prompt.size(), good,
                    error.empty() ? "" : " threw: ", error.c_str());
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        ++failures;
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("mlx_muse15_window: %d failures\n", failures);
    return failures ? 1 : 0;
}
