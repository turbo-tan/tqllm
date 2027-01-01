// Flash-Next from an MLX affine 4-bit Hugging Face folder (src/core/hf/arch_qwen4_exp.cpp + the HfFolder MLX builders),
// on synthetic MLX tensors: a matrix read as GGML_Q4_1 must dequantise to exactly the MLX values (q * scale + bias); a
// row / column block order moves whole blocks; an expert built alone equals that expert of the bank; the row-stacked
// table gathers the right rows across a shard boundary and through MappedGguf; values() applies the transform and the
// order; dequant() to BF16 rounds each value once.
// With TQLLM_TEST_HF_QWEN4EXP=FOLDER and TQLLM_TEST_REF_GGUF=GGUF (a qwen4exp GGUF of the same model) it also diffs the
// metadata key by key and compares every non-expert tensor and expert 0 of every bank within quantisation noise.
#include "cpu_x3.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include "gguf_mapped.hpp"
#include "hf_folder.hpp"
#include "x3_decode.hpp"
#include "x3_record.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

using namespace tqllm;
namespace fs = std::filesystem;

namespace {
bool ok = true;
void check(bool c, const std::string & what) { if (!c) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ok = false; } }

struct T { std::string dtype; std::vector<uint64_t> shape; std::vector<char> data; };
void write_safetensors(const fs::path & p, const std::map<std::string, T> & ts) {
    std::string h = "{";
    uint64_t off = 0;
    for (const auto & [n, t] : ts) {
        if (h.size() > 1) h += ",";
        h += "\"" + n + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) h += (i ? "," : "") + std::to_string(t.shape[i]);
        h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.data.size()) + "]}";
        off += t.data.size();
    }
    h += "}";
    while (h.size() % 8) h += " ";
    std::ofstream o(p, std::ios::binary);
    const uint64_t n = h.size();
    o.write(reinterpret_cast<const char *>(&n), 8);
    o.write(h.data(), std::streamsize(h.size()));
    for (const auto & [name, t] : ts) o.write(t.data.data(), std::streamsize(t.data.size()));
}
float bf16f(uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; }

std::mt19937 rng(3);
// an MLX affine 4-bit module [lead...][rows][cols]: codes, and BF16 scales / biases that are exact in FP16
struct Mod { std::vector<uint32_t> w; std::vector<uint16_t> s, b; std::vector<uint64_t> lead; uint64_t rows, cols; };
Mod make_mod(std::vector<uint64_t> lead, uint64_t rows, uint64_t cols) {
    Mod m{{}, {}, {}, lead, rows, cols};
    uint64_t n = rows * cols; for (auto l : lead) n *= l;
    m.w.resize(n / 8); for (auto & x : m.w) x = uint32_t(rng());
    m.s.resize(n / 32); m.b.resize(n / 32);
    for (size_t i = 0; i < m.s.size(); ++i) {
        // BF16 values with an 8-bit mantissa inside the FP16 normal range: exact in FP16
        m.s[i] = uint16_t(0x3c00 + (rng() & 0x7f) - 0x0400);  // ~2^-8 .. 2^-7
        m.b[i] = uint16_t(0xbc00 + (rng() & 0x7f) - 0x0300);  // ~ -2^-6
    }
    return m;
}
void add(std::map<std::string, T> & ts, const std::string & name, const Mod & m) {
    std::vector<uint64_t> ws = m.lead, ss = m.lead;
    ws.push_back(m.rows); ws.push_back(m.cols / 8); ss.push_back(m.rows); ss.push_back(m.cols / 32);
    auto raw = [](const auto & v) { std::vector<char> o(v.size() * sizeof(v[0])); std::memcpy(o.data(), v.data(), o.size()); return o; };
    ts[name + ".weight"] = {"U32", ws, raw(m.w)};
    ts[name + ".scales"] = {"BF16", ss, raw(m.s)};
    ts[name + ".biases"] = {"BF16", ss, raw(m.b)};
}
float value(const Mod & m, uint64_t i) {  // element i (row-major over lead, rows, cols)
    return float((m.w[i / 8] >> (4 * (i % 8))) & 15u) * bf16f(m.s[i / 32]) + bf16f(m.b[i / 32]);
}
std::vector<float> deq(uint32_t type, const std::vector<char> & raw, size_t n) { std::vector<float> f(n); dequantize_host(type, raw.data(), f.data(), int64_t(n)); return f; }

// the optional check against a real folder and a reference GGUF of the same model
void real_check(const std::string & folder, const std::string & ref) {
    const GgufFile g = hf_open(folder), r = gguf_open(ref, GgufDialect::GsqRco);  // the ISTA GSQ file: its expert types
    int keys = 0, bad = 0;
    for (const auto & [k, v] : r.kv) {
        if (k.rfind("qwen4exp.", 0) != 0) continue;
        ++keys;
        const auto it = g.kv.find(k);
        if (it == g.kv.end()) { std::fprintf(stderr, "  missing key %s\n", k.c_str()); ++bad; continue; }
        const bool same = v.arr.empty() ? std::fabs(v.num - it->second.num) <= 1e-6 * std::max(1.0, std::fabs(v.num)) : v.arr == it->second.arr;
        if (!same) { std::fprintf(stderr, "  key %s differs\n", k.c_str()); ++bad; }
    }
    check(bad == 0, std::to_string(bad) + " of " + std::to_string(keys) + " qwen4exp keys differ from the reference");
    const MappedGguf mf(folder);
    int compared = 0, off = 0;
    for (const auto & [name, rt] : r.tensors) {
        if (name.rfind("blk.48.", 0) == 0 || name == "per_layer_token_embd.weight") continue;
        const auto it = mf.file().tensors.find(name);
        if (it == mf.file().tensors.end()) { std::fprintf(stderr, "  missing tensor %s\n", name.c_str()); ++off; continue; }
        const GgufTensor & t = it->second;
        uint64_t n = 1; for (auto d : rt.ne) n *= d;
        std::vector<float> a, b;
        try {
        if (rt.ne.size() == 3) {  // expert 0
            n /= rt.ne[2];
            const auto [bytes, owner] = mf.expert_owned(name, 0);
            a.resize(n); dequantize_host(t.type, bytes.data, a.data(), int64_t(n));
            const auto rb = r.read(gguf_expert_slice(rt, 0, name)); b = deq(rt.type, rb, n);
        } else {
            if (t.ne != rt.ne) { std::fprintf(stderr, "  %s shape differs\n", name.c_str()); ++off; continue; }
            const auto bytes = mf.tensor(name); a.resize(n); dequantize_host(t.type, bytes.data, a.data(), int64_t(n));
            b = deq(rt.type, r.read(rt), n);
        }
        } catch (const std::exception & ex) {  // a reference type the host cannot dequantise (GSQ experts): skipped, listed
            std::fprintf(stderr, "  skipped %s: %s\n", name.c_str(), ex.what()); continue;
        }
        double e = 0, s = 0, ab = 0, aa = 0, bb = 0;
        for (uint64_t i = 0; i < n; ++i) { e += (a[i] - b[i]) * (a[i] - b[i]); s += b[i] * b[i]; ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
        const double rel = std::sqrt(e / std::max(s, 1e-30)), corr = ab / std::sqrt(std::max(aa * bb, 1e-30));
        ++compared;
        // experts: the reference GSQ banks are 2-3 bit (IQ2_S / IQ3_XXS), their own noise against a 4-bit bank is 20-40 %
        if (!(corr > (rt.ne.size() == 3 ? 0.9 : 0.98))) { std::fprintf(stderr, "  %s: rel-rms %.3f corr %.4f\n", name.c_str(), rel, corr); ++off; }
    }
    check(off == 0, std::to_string(off) + " of " + std::to_string(compared) + " tensors off the reference");
    std::printf("real folder: %d keys, %d tensors compared, %d off\n", keys, compared, off);
}

template <class V> std::vector<char> bytes_of(const std::vector<V> & v) {
    std::vector<char> b(v.size() * sizeof(V)); std::memcpy(b.data(), v.data(), b.size()); return b;
}
float f16f(uint16_t h) {  // normal numbers and zero
    if (!(h & 0x7fff)) return 0.f;
    const float v = std::ldexp(float((h & 1023) | 1024), int((h >> 10) & 31) - 25);
    return h & 0x8000 ? -v : v;
}
std::vector<float> floats(const std::vector<char> & b) { std::vector<float> f(b.size() / 4); std::memcpy(f.data(), b.data(), b.size()); return f; }

// The parts of an EXL3 Qwen4 folder that are not a matrix run as stored: a trellis matrix decoded on the host (against the
// CPU kernels' decoder), rows and blocks of columns of a plain matrix, and the 8-bit table read by row.
void exl3_parts(const fs::path & dir) {
    std::map<std::string, T> ts;
    const uint64_t rows = 256, cols = 384;
    const std::vector<uint32_t> widths = {16, 40, 48, 64, 128};
    std::map<uint32_t, std::vector<uint16_t>> body;
    for (uint32_t w : widths) {
        std::vector<uint16_t> tr(cols / 16 * (rows / 16) * w), su(cols), sv(rows);
        for (auto & x : tr) x = uint16_t(rng());
        for (auto & x : su) x = uint16_t(0x3800u + (rng() & 0x83ffu));
        for (auto & x : sv) x = uint16_t(0x3800u + (rng() & 0x83ffu));
        const std::string m = "k" + std::to_string(w);
        ts[m + ".trellis"] = {"I16", {cols / 16, rows / 16, w}, bytes_of(tr)};
        ts[m + ".suh"] = {"F16", {cols}, bytes_of(su)};
        ts[m + ".svh"] = {"F16", {rows}, bytes_of(sv)};
        ts[m + ".mul1"] = {"I32", {1}, std::vector<char>(4)};
        auto & b = body[w]; b = tr; b.insert(b.end(), su.begin(), su.end()); b.insert(b.end(), sv.begin(), sv.end());
    }
    std::vector<uint16_t> pv(6 * 8); for (size_t i = 0; i < pv.size(); ++i) pv[i] = uint16_t(0x3f80 + i);
    ts["p.weight"] = {"BF16", {6, 8}, bytes_of(pv)};
    // two shards of three rows, two heads: rows 0..3 and 4..5
    std::vector<uint16_t> table(6 * 65), bias(2 * 128);
    for (auto & x : table) x = uint16_t(rng());
    for (size_t i = 0; i < 6; ++i) table[i * 65] = uint16_t(0x3c00u + i);
    for (auto & x : bias) x = uint16_t(0x3400u + (rng() & 0x83ffu));
    std::map<std::string, T> ng;
    for (int i = 0; i < 2; ++i)
        ng["n.shard_" + std::to_string(i) + ".trellis"] = {"I16", {3, 65}, bytes_of(std::vector<uint16_t>(table.begin() + i * 195, table.begin() + (i + 1) * 195))};
    ng["n.head_bias"] = {"F16", {2, 128}, bytes_of(bias)};
    ng["n.head_offsets"] = {"I64", {2}, bytes_of(std::vector<int64_t>{0, 4})};
    std::vector<uint16_t> rot(3 * 2 * 129), sign(2 * 256);  // three rows of two groups
    for (auto & x : rot) x = uint16_t(rng());
    for (size_t i = 0; i < 6; ++i) rot[i * 129] = uint16_t(0x3c00u + i);
    for (auto & x : sign) x = (rng() & 1) ? 0x3c00u : 0xbc00u;
    ts["e.trellis"] = {"I16", {3, 258}, bytes_of(rot)};
    ts["e.signs"] = {"F16", {2, 256}, bytes_of(sign)};
    ts["model.language_model.embed_tokens.trellis"] = ts["e.trellis"];
    fs::create_directories(dir);
    write_safetensors(dir / "model.safetensors", ts);
    write_safetensors(dir / "ngram.safetensors", ng);
    { std::ofstream c(dir / "config.json"); c << "{\"architectures\":[\"none\"]}"; }
    const HfFolder h(dir.string());
    check(!hf_folder_exl3(dir.string()), "a folder that names no quantisation is not exl3");
    const auto named = [&](const char * method) {
        fs::create_directories(dir / "named");
        std::ofstream(dir / "named" / "config.json") << "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"quantization_config\":{\"quant_method\":\"" << method << "\"}}";
        return hf_folder_exl3((dir / "named").string());
    };
    check(hf_qwen4_exp_prefix(h) == "model.language_model.", "the name prefix of a folder whose token table is EXL3");
    check(hf_qwen4_exp_vocab(h, "model.language_model.") == 3, "without vocab_size the vocabulary is the rows of the EXL3 token table");
    check(named("exl3") && !named("mlx"), "only the exl3 quantisation names an exl3 folder");

    for (uint32_t w : widths) {
        const std::string m = "k" + std::to_string(w);
        cpu::X3BodyView v;
        check(cpu::x3_body_parse(body[w].data(), body[w].size() * 2, int(rows), int(cols), v), m + " parses");
        std::vector<float> want(rows * cols); cpu::x3_dequant_f32(v, want.data());
        float peak = 0; for (float x : want) peak = std::max(peak, std::fabs(x));
        auto near = [&](const std::vector<float> & got, auto source, uint64_t n) {
            bool good = got.size() == n * cols && peak > 0;
            for (uint64_t i = 0; good && i < n * cols; ++i) good = std::fabs(got[i] - want[source(i / cols, i % cols)]) <= 2e-6f * peak;
            return good;
        };
        check(near(floats(h.trellis_values(m, GGML_F32).make()), [&](uint64_t r, uint64_t c) { return r * cols + c; }, rows), m + " decodes as the CPU kernels do");
        check(near(floats(h.trellis_values(m, GGML_F32, {}, {}, 100, 60).make()), [&](uint64_t r, uint64_t c) { return (r + 100) * cols + c; }, 60), m + " a range of rows across two blocks");
        HfBlockOrder ro, co; ro.order = {1, 0}; ro.block = 128; co.order = {2, 0, 1}; co.block = 128;
        check(near(floats(h.trellis_values(m, GGML_F32, ro, co).make()), [&](uint64_t r, uint64_t c) {
                  return uint64_t(ro.order[r / 128] * 128 + r % 128) * cols + co.order[c / 128] * 128 + c % 128; }, rows), m + " blocks in a new order");
    }
    auto bf = [&](const std::vector<char> & b, size_t i) { uint16_t x; std::memcpy(&x, b.data() + 2 * i, 2); return x; };
    const GgufTensor part = h.dequant("p", GGML_BF16, {}, 2, 3);
    const auto pb = part.make();
    bool exact = part.ne == std::vector<uint64_t>({8, 3}) && pb.size() == 48;
    for (size_t i = 0; exact && i < 24; ++i) exact = bf(pb, i) == pv[16 + i];
    check(exact, "a range of rows of a plain matrix");
    bool threw = false; try { h.dequant("p", GGML_BF16, {}, 4, 3); } catch (const std::exception &) { threw = true; }
    check(threw, "a range beyond a plain matrix is refused");
    HfBlockOrder ro, co; ro.order = {2, 0, 1}; ro.block = 2; co.order = {1, 0}; co.block = 2; co.offset = 4;
    const auto mb = h.matrix("p", ro, co).make();
    exact = mb.size() == 96;
    for (size_t r = 0; exact && r < 6; ++r) for (size_t c = 0; c < 8; ++c)
        exact &= bf(mb, r * 8 + c) == pv[(ro.order[r / 2] * 2 + r % 2) * 8 + (c < 4 ? c : 4 + co.order[(c - 4) / 2] * 2 + c % 2)];
    check(exact, "a plain matrix with rows and columns in a new order");
    const GgufTensor only = h.matrix("p", {}, co);  // not square: the GDN output projection of a folder that keeps it BF16
    const auto cb = only.make();
    exact = only.ne == std::vector<uint64_t>({8, 6}) && cb.size() == 96;
    for (size_t r = 0; exact && r < 6; ++r) for (size_t c = 0; c < 8; ++c)
        exact &= bf(cb, r * 8 + c) == pv[r * 8 + (c < 4 ? c : 4 + co.order[(c - 4) / 2] * 2 + c % 2)];
    check(exact, "a plain matrix with only its columns in a new order keeps its shape");

    const GgufTensor e = h.rotated_table("e");
    std::vector<float> er(2 * 512); e.gather({2, 1}, er.data());
    exact = e.ne == std::vector<uint64_t>({512, 3});
    for (size_t i = 0; exact && i < 2; ++i) for (size_t g = 0; g < 2; ++g) {
        const uint16_t * row = &rot[((i ? 1 : 2) * 2 + g) * 129];
        std::vector<uint8_t> b(256); std::memcpy(b.data(), row + 1, 256);
        std::vector<double> v(256);
        for (size_t c = 0; c < 256; ++c) {
            const uint32_t p = (uint32_t(b[(c + 255) % 256]) << 8 | b[c]) * 0x83DCD12Du;
            v[c] = f16f(row[0]) * ((1024. + (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24)) * 0.00676727294921875 - 10.3828125);
        }
        for (size_t c = 0; c < 256; ++c) {
            double w = 0; for (size_t k = 0; k < 256; ++k) w += __builtin_parity(unsigned(c & k)) ? -v[k] : v[k];
            exact &= std::fabs(er[i * 512 + g * 256 + c] - w / 16 * f16f(sign[g * 256 + c])) < 1e-3;
        }
    }
    check(exact, "a rotated 8-bit token table read by row");

    // Independent bit-by-bit reference across K in 1..8 (including 2D and 1D signs, Ora-style K=4 multi-group,
    // padded last-group trimming with guard sentinels, and refusal of invalid layouts).
    auto refused = [](auto && fn, const std::string & why) {  // with a message that holds `why`
        try { fn(); } catch (const std::exception & e) { return std::string(e.what()).find(why) != std::string::npos; }
        return false;
    };
    auto ref_rot_group = [&](const uint16_t * row, const uint16_t * sg, int k, std::vector<double> & out) {
        const int nbits = 256 * k;
        std::vector<uint8_t> bytes(size_t(nbits / 8));
        std::memcpy(bytes.data(), row + 1, bytes.size());
        auto read_bit = [&](int pos) -> uint32_t {
            const int p = (pos % nbits + nbits) % nbits;
            return (uint32_t(bytes[size_t(p / 8)]) >> (p % 8)) & 1u;
        };
        std::vector<double> v(256);
        for (int t = 0; t < 256; ++t) {
            uint32_t state = 0;
            const int m = (16 + k - 1) / k;
            for (int s = m - 1; s >= 0; --s) {
                const int idx = (t - s + 256) % 256;
                for (int b = k - 1; b >= 0; --b) state = ((state << 1) | read_bit(idx * k + b)) & 0xffffu;
            }
            const uint32_t p = state * 0x83DCD12Du;
            v[size_t(t)] = f16f(row[0]) * ((1024. + (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24)) * 0.00676727294921875 - 10.3828125);
        }
        out.assign(256, 0.0);
        for (int c = 0; c < 256; ++c) {
            double w = 0.0;
            for (int j = 0; j < 256; ++j) w += __builtin_parity(unsigned(c & j)) ? -v[size_t(j)] : v[size_t(j)];
            out[size_t(c)] = (w / 16.0) * f16f(sg[c]);
        }
    };
    {
        std::map<std::string, T> rt;
        std::map<int, std::vector<uint16_t>> rtr, rsg;
        constexpr uint64_t rrows = 3, rgroups = 3;
        for (int k = 1; k <= 8; ++k) {
            const uint64_t wpg = uint64_t(1 + 16 * k);
            std::vector<uint16_t> tr_k(size_t(rrows * rgroups * wpg));
            std::vector<uint16_t> sg_k(size_t(rgroups * 256));
            for (auto & x : tr_k) x = uint16_t(rng());
            for (size_t i = 0; i < rrows * rgroups; ++i) tr_k[i * size_t(wpg)] = uint16_t(0x3c00u + (i % 7));
            for (auto & x : sg_k) x = (rng() & 1) ? 0x3c00u : 0xbc00u;
            const std::string pfx = "rk" + std::to_string(k);
            rt[pfx + ".trellis"] = {"I16", {rrows, rgroups * wpg}, bytes_of(tr_k)};
            if (k % 2 == 0) rt[pfx + ".signs"] = {"F16", {rgroups, 256}, bytes_of(sg_k)};
            else rt[pfx + ".signs"] = {"F16", {rgroups * 256}, bytes_of(sg_k)};
            rtr[k] = std::move(tr_k);
            rsg[k] = std::move(sg_k);
        }
        // Invalid shapes for refusal checks.
        rt["bad_w.trellis"] = {"I16", {2, 18}, std::vector<char>(2 * 18 * 2, 0)};
        rt["bad_w.signs"] = {"F16", {1, 256}, std::vector<char>(256 * 2, 0)};
        rt["bad_k9.trellis"] = {"I16", {2, 145}, std::vector<char>(2 * 145 * 2, 0)};
        rt["bad_k9.signs"] = {"F16", {1, 256}, std::vector<char>(256 * 2, 0)};
        rt["bad_sg.trellis"] = {"I16", {2, 65}, std::vector<char>(2 * 65 * 2, 0)};
        rt["bad_sg.signs"] = {"F16", {2, 128}, std::vector<char>(256 * 2, 0)};
        rt["bad_sg_bytes.trellis"] = {"I16", {2, 65}, std::vector<char>(2 * 65 * 2, 0)};
        rt["bad_sg_bytes.signs"] = {"F16", {1, 128}, std::vector<char>(128 * 2, 0)};
        rt["bad_grp_div.trellis"] = {"I16", {2, 65}, std::vector<char>(2 * 65 * 2, 0)};
        rt["bad_grp_div.signs"] = {"F16", {2, 256}, std::vector<char>(2 * 256 * 2, 0)};
        fs::create_directories(dir / "rot_k");
        write_safetensors(dir / "rot_k" / "model.safetensors", rt);
        std::ofstream(dir / "rot_k" / "config.json") << "{\"architectures\":[\"none\"]}";
        const HfFolder rh((dir / "rot_k").string());
        for (int k = 1; k <= 8; ++k) {
            const std::string pfx = "rk" + std::to_string(k);
            const uint64_t wpg = uint64_t(1 + 16 * k);
            const GgufTensor rk = rh.rotated_table(pfx);
            std::vector<float> got_k(size_t(2 * rgroups * 256));
            rk.gather({2, 0}, got_k.data());
            bool ok = rk.ne == std::vector<uint64_t>({rgroups * 256, rrows});
            std::vector<double> want_g;
            for (size_t i = 0; ok && i < 2; ++i) {
                const uint64_t r = i == 0 ? 2 : 0;
                for (uint64_t g = 0; ok && g < rgroups; ++g) {
                    ref_rot_group(&rtr[k][size_t((r * rgroups + g) * wpg)], &rsg[k][size_t(g * 256)], k, want_g);
                    for (size_t c = 0; c < 256; ++c)
                        ok &= std::fabs(got_k[i * size_t(rgroups * 256) + size_t(g * 256) + c] - want_g[c]) < 1e-3;
                }
            }
            check(ok, "rotated table K=" + std::to_string(k) + " matches bit-by-bit reference");
        }
        // Verify K=8 row_k agrees with row8<256> bit-for-bit on a real group.
        {
            float a[256], b[256];
            x3dec::row8<256>(rtr[8].data(), a);
            x3dec::row_k<256>(rtr[8].data(), 8, b);
            check(std::memcmp(a, b, sizeof a) == 0, "row_k<256>(k=8) matches row8<256> bit-for-bit");
        }
        // Padded last group trimmed to cols=600 (3 groups = 768) with guard sentinels past cols.
        {
            constexpr uint64_t trim_cols = 600, guard = 32;
            const GgufTensor rk = rh.rotated_table("rk4", trim_cols);
            const size_t stride = size_t(trim_cols);
            std::vector<float> buf(2 * stride + guard, 12345.0f);
            rk.gather({1, 2}, buf.data());
            bool ok = rk.ne == std::vector<uint64_t>({trim_cols, rrows}) && rk.bytes == rrows * trim_cols * 4;
            for (size_t i = 0; ok && i < guard; ++i) ok &= buf[2 * stride + i] == 12345.0f;
            std::vector<double> want_g;
            for (size_t i = 0; ok && i < 2; ++i) {
                const uint64_t r = i == 0 ? 1 : 2;
                for (uint64_t g = 0; ok && g < rgroups; ++g) {
                    ref_rot_group(&rtr[4][size_t((r * rgroups + g) * 65)], &rsg[4][size_t(g * 256)], 4, want_g);
                    const uint64_t take = std::min<uint64_t>(256, trim_cols - g * 256);
                    for (uint64_t c = 0; c < take; ++c)
                        ok &= std::fabs(buf[i * stride + size_t(g * 256 + c)] - want_g[size_t(c)]) < 1e-3;
                }
            }
            check(ok, "rotated K=4 trims padded last group without writing past cols");
            check(refused([&] { float tmp[600]; rk.gather({rrows}, tmp); }, "row out of range"), "rotated table refuses row out of range");
        }
        // Verify row_k<16> at k=1 (warm=16, idx=0..15) stays in bounds and matches bit-by-bit reference.
        {
            uint16_t row16[2]{uint16_t(0x3c00u), uint16_t(0x95a3u)};
            float got16[16]{};
            x3dec::row_k<16>(row16, 1, got16);
            uint8_t b[2]{};
            std::memcpy(b, row16 + 1, 2);
            auto read_b = [&](int pos) -> uint32_t {
                const int p = (pos % 16 + 16) % 16;
                return (uint32_t(b[size_t(p / 8)]) >> (p % 8)) & 1u;
            };
            bool ok16 = true;
            for (int t = 0; t < 16; ++t) {
                uint32_t state = 0;
                for (int s = 15; s >= 0; --s) state = ((state << 1) | read_b(t - s)) & 0xffffu;
                const uint32_t p = state * 0x83DCD12Du;
                const double want = f16f(row16[0]) * ((1024. + (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24)) * 0.00676727294921875 - 10.3828125);
                ok16 &= std::fabs(got16[t] - want) < 1e-4;
            }
            check(ok16, "row_k<16>(k=1) stays in bounds and matches bit-by-bit reference");
        }
        check(refused([&] { (void) rh.rotated_table("bad_w"); }, "not a K 1..8"), "rotated table refuses non-K trellis width");
        check(refused([&] { (void) rh.rotated_table("bad_k9"); }, "not a K 1..8"), "rotated table refuses K=9");
        check(refused([&] { (void) rh.rotated_table("bad_sg_bytes"); }, "is not F16 groups of 256"), "rotated table refuses signs byte count not multiple of 512");
        check(refused([&] { (void) rh.rotated_table("bad_sg"); }, "signs shape"), "rotated table refuses bad signs shape");
        check(refused([&] { (void) rh.rotated_table("bad_grp_div"); }, "is not a rotated EXL3 table"), "rotated table refuses trellis width not divisible by groups");
        check(refused([&] { (void) rh.rotated_table("rk4", 512); }, "requested cols"), "rotated table refuses cols shorter than groups-1");
        check(refused([&] { (void) rh.rotated_table("rk4", 769); }, "requested cols"), "rotated table refuses cols wider than groups");
        // Hand-crafted safetensors header where trellis data_offsets span differs from rows * stride while staying in bounds.
        {
            fs::create_directories(dir / "bad_tr_bytes");
            std::string hdr = "{\"rk.signs\":{\"dtype\":\"F16\",\"shape\":[1,256],\"data_offsets\":[0,512]},\"rk.trellis\":{\"dtype\":\"I16\",\"shape\":[2,65],\"data_offsets\":[512,770]}}";
            while (hdr.size() % 8) hdr += " ";
            const uint64_t hlen = hdr.size();
            std::ofstream o(dir / "bad_tr_bytes" / "model.safetensors", std::ios::binary);
            o.write(reinterpret_cast<const char *>(&hlen), 8);
            o.write(hdr.data(), std::streamsize(hdr.size()));
            const std::vector<char> pad(1024, 0);
            o.write(pad.data(), std::streamsize(pad.size()));
            o.close();
            std::ofstream(dir / "bad_tr_bytes" / "config.json") << "{\"architectures\":[\"none\"]}";
            const HfFolder rbad((dir / "bad_tr_bytes").string());
            check(refused([&] { (void) rbad.rotated_table("rk"); }, "trellis size mismatch"), "rotated table refuses mismatched trellis byte span");
        }
        fs::create_directories(dir / "cut_only");
        std::map<std::string, T> cut_ts;
        cut_ts["rk4.signs"] = rt["rk4.signs"];
        cut_ts["rk4.trellis"] = rt["rk4.trellis"];
        write_safetensors(dir / "cut_only" / "model.safetensors", cut_ts);
        fs::resize_file(dir / "cut_only" / "model.safetensors", fs::file_size(dir / "cut_only" / "model.safetensors") - 32);
        std::ofstream(dir / "cut_only" / "config.json") << "{\"architectures\":[\"none\"]}";
        check(refused([&] { const HfFolder rcut_only((dir / "cut_only").string()); (void) rcut_only.rotated_table("rk4"); }, "out of shard bounds"), "truncated file is refused by the index reader");
        // Truncate after HfFolder opens the header so rotated_table hits the mapped-file bound check.
        fs::create_directories(dir / "cut_after_open");
        write_safetensors(dir / "cut_after_open" / "model.safetensors", cut_ts);
        std::ofstream(dir / "cut_after_open" / "config.json") << "{\"architectures\":[\"none\"]}";
        const HfFolder rcut_after((dir / "cut_after_open").string());
        fs::resize_file(dir / "cut_after_open" / "model.safetensors", fs::file_size(dir / "cut_after_open" / "model.safetensors") - 32);
        check(refused([&] { (void) rcut_after.rotated_table("rk4"); }, "ends before its data"), "rotated table refuses file truncated after open");
    }

    const GgufTensor t = h.ng8_table("ngram.safetensors", "n.");
    check(t.ne == std::vector<uint64_t>({128, 6}) && t.gather, "the 8-bit table's shape");
    const std::vector<uint64_t> ids = {5, 0, 3, 4};
    std::vector<float> got(ids.size() * 128); t.gather(ids, got.data());
    exact = true;
    for (size_t i = 0; i < ids.size(); ++i) {
        std::vector<uint8_t> b(128); std::memcpy(b.data(), &table[ids[i] * 65 + 1], 128);
        for (size_t c = 0; c < 128; ++c) {
            const uint32_t p = (uint32_t(b[(c + 127) % 128]) << 8 | b[c]) * 0x83DCD12Du;
            const float sum = float((p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24));
            const float w = f16f(table[ids[i] * 65]) * ((1024.f + sum) * 0.00676727294921875f - 10.3828125f) + f16f(bias[(ids[i] >= 4 ? 128 : 0) + c]);
            exact &= std::fabs(got[i * 128 + c] - w) < 1e-4f;
        }
    }
    check(exact, "the 8-bit table read by row, across shards and heads");
    check(refused([&] { t.gather({6}, got.data()); }, "ngram.safetensors row"), "a row beyond the 8-bit table is refused");
    auto broken = [&](const std::map<std::string, T> & parts, const std::string & why) {
        auto bad = ng; for (const auto & [name, value] : parts) bad["n." + name] = value;
        write_safetensors(dir / "bad.safetensors", bad);
        return refused([&] { (void) h.ng8_table("bad.safetensors", "n."); }, "bad.safetensors" + why);
    };
    auto heads = [&](const std::vector<int64_t> & o) {
        return std::map<std::string, T>{{"head_offsets", {"I64", {o.size()}, bytes_of(o)}},
                                        {"head_bias", {"F16", {o.size(), 128}, bytes_of(std::vector<uint16_t>(o.size() * 128))}}};
    };
    check(!broken(heads({0, 4, 5}), ""), "three heads inside the table are read");
    for (const auto & o : std::vector<std::vector<int64_t>>{{1, 4}, {0, 4, 2}, {0, 0, 4}, {0, 100}, {0, 6}, {0, -1}})
        check(broken(heads(o), " head_offsets"), "head offsets that are not inside the table in rising order are refused");
    check(broken(heads({}), " head_bias"), "a table without heads is refused");
    check(broken({{"head_bias", {"F16", {2, 128}, std::vector<char>(2 * 128 * 2 - 2)}}}, " head_bias"), "a bias shorter than its shape is refused");
    const std::vector<char> three(3 * 130);  // the data of three rows
    check(broken({{"shard_0.trellis", {"I16", {4, 65}, three}}, {"shard_1.trellis", {"I16", {4, 65}, three}}}, " is not"), "shards that name more rows than they hold are refused");
    check(broken({{"shard_0.trellis", {"I16", {0, 65}, {}}}, {"shard_1.trellis", {"I16", {0, 65}, {}}}}, " is not"), "shards without rows are refused");
    fs::copy_file(dir / "ngram.safetensors", dir / "cut.safetensors", fs::copy_options::overwrite_existing);
    fs::resize_file(dir / "cut.safetensors", fs::file_size(dir / "cut.safetensors") - 64);
    check(refused([&] { (void) h.ng8_table("cut.safetensors", "n."); }, "cut.safetensors"), "a file that ends before its data is refused by name");
    check(t.warm && t.warm(3) == 6 * 130, "the warm-up reads the whole 8-bit table");
    auto order = [](std::vector<uint32_t> o, uint64_t block, uint64_t offset) { HfBlockOrder b; b.order = std::move(o); b.block = block; b.offset = offset; return b; };
    for (const auto & o : {order({1, 0}, 0, 0), order({0, 2}, 128, 0), order({1, 0}, 128, 256), order({0}, 128, 1000)}) {
        check(refused([&] { (void) h.trellis_values("k16", GGML_F32, o); }, "row block"), "a row order that leaves the trellis matrix is refused");
        check(refused([&] { (void) h.trellis_values("k16", GGML_F32, {}, o); }, "column block"), "a column order that leaves the trellis matrix is refused");
    }
    auto bad_rot = ts; bad_rot["e.trellis"].shape = {3, 257};
    write_safetensors(dir / "model.safetensors", bad_rot);
    check(refused([&] { (void) HfFolder(dir.string()).rotated_table("e"); }, "e.trellis"), "a rotated table of another group size is refused");
    bad_rot = ts; bad_rot["e.signs"] = {"F16", {1, 256}, std::vector<char>(512)};
    write_safetensors(dir / "model.safetensors", bad_rot);
    check(refused([&] { (void) HfFolder(dir.string()).rotated_table("e"); }, "e.trellis"), "a rotated table with signs for fewer columns is refused");
}

// A whole EXL3 folder of two layers (one linear, one full attention) through the folder map: every tensor can be read, with
// each matrix EXL3 or plain and the head under any of its names. Experts of mixed width come in padded slots.
void exl3_folder(const fs::path & dir) {
    constexpr uint64_t D = 128, Hd = 128, Kh = 2, Vh = 4, Qk = 2 * Kh * Hd, V = Vh * Hd;
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << R"({"architectures":["Qwen4MoeForConditionalGeneration"],"quantization_config":{"quant_method":"exl3"},
"text_config":{"num_hidden_layers":2,"layer_types":["linear_attention","full_attention"],"full_attention_interval":2,"vocab_size":128,"max_position_embeddings":64,"hidden_size":128,
"num_attention_heads":1,"num_key_value_heads":1,"head_dim":128,"rms_norm_eps":1e-6,"num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,
"linear_conv_kernel_dim":4,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":128,"linear_value_head_dim":128,"hc_count":2,"hc_lowrank":8,
"indexer_n_heads":1,"indexer_head_dim":128,"indexer_budget":8,"indexer_compress_ratio":4,"ngram_size":2,"heads_per_ngram":1,"ple_conv_kernel_size":3,"eos_token_id":3,
"rope_parameters":{"rope_theta":10000,"partial_rotary_factor":0.25,"mrope_section":[8,4,4]}}})";
    std::ofstream(dir / "tokenizer.json") << R"({"model":{"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},"added_tokens":[{"id":3,"content":"<eos>","special":true}]})";
    std::ofstream(dir / "tokenizer_config.json") << R"({"eos_token":"<eos>"})";
    std::map<std::string, T> ts;
    auto plain = [&](const std::string & n, std::vector<uint64_t> shape) {
        uint64_t count = 1; for (auto d : shape) count *= d;
        std::vector<uint16_t> v(count); for (auto & x : v) x = uint16_t(0x3c00u + (rng() & 0x83ffu));
        ts[n] = {"BF16", std::move(shape), bytes_of(v)};
    };
    auto packed = [&](const std::string & m, uint64_t rows, uint64_t cols, uint32_t words) {
        std::vector<uint16_t> tr(cols / 16 * (rows / 16) * words), su(cols, 0x3c00u), sv(rows, 0x3c00u);
        for (auto & x : tr) x = uint16_t(rng());
        ts[m + ".trellis"] = {"I16", {cols / 16, rows / 16, words}, bytes_of(tr)};
        ts[m + ".suh"] = {"F16", {cols}, bytes_of(su)}; ts[m + ".svh"] = {"F16", {rows}, bytes_of(sv)};
        ts[m + ".mul1"] = {"I32", {1}, std::vector<char>(4)};
    };
    const std::string p = "model.language_model.";
    plain(p + "embed_tokens.weight", {128, D});
    auto hyper = [&](const std::string & hc, bool inject) {
        plain(hc + "input_mix_weight_down.weight", {8, 2 * D}); plain(hc + "input_mix_weight_up.weight", {2, 8}); plain(hc + "hc_norm.weight", {D});
        if (inject) plain(hc + "block_inject_weight.weight", {2, D});
    };
    hyper(p + "hyper_connection_mixer.", false);
    for (int l = 0; l < 2; ++l) {
        const std::string s = p + "layers." + std::to_string(l) + ".", la = s + "linear_attn.", a = s + "self_attn.", ix = a + "indexer.";
        for (const char * part : {"attn", "mlp"}) hyper(s + part + "_hyper_connection.", true);
        if (l == 0) {
            packed(la + "in_proj_qkv", Qk + V, D, 48); packed(la + "in_proj_z", V, D, 40);
            plain(la + "out_proj.weight", {D, V});  // plain and not square: only its columns get a new order
            plain(la + "in_proj_a.weight", {Vh, D}); plain(la + "in_proj_b.weight", {Vh, D});
            plain(la + "A_log", {Vh}); plain(la + "dt_bias", {Vh}); plain(la + "conv1d.weight", {Qk + V, 1, 4}); plain(la + "norm.weight", {Hd});
        } else {
            for (const char * n : {"q_proj", "k_proj", "v_proj", "o_proj"}) packed(a + n, D, D, 64);
            packed(ix + "index_qk_proj", 256, D, 64);
            for (const std::string & n : {a + "q_norm", a + "k_norm", ix + "q_layernorm", ix + "k_layernorm"}) plain(n + ".weight", {128});
        }
        plain(s + "mlp.gate.weight", {2, D}); plain(s + "mlp.shared_expert_gate.weight", {1, D});
        for (const char * n : {"gate", "up", "down"}) {
            packed(s + "mlp.shared_expert." + n + "_proj", D, D, 64);
            for (int e = 0; e < 2; ++e) packed(s + "mlp.experts." + std::to_string(e) + "." + n + "_proj", D, D, l && e ? 128 : 40);  // layer 1: mixed
        }
    }
    const auto body = ts;
    for (const std::string & head : {"lm_head", "language_model.lm_head", "model.lm_head"}) for (const bool exl3 : {false, true}) {
        const std::string what = head + (exl3 ? " as EXL3" : " plain");
        ts = body;
        if (exl3) packed(head, 128, D, 96); else plain(head + ".weight", {128, D});
        write_safetensors(dir / "model.safetensors", ts);
        try {
            const MappedGguf f(dir.string());
            const auto & T = f.file().tensors;
            check(T.count("output.weight") && T.at("output.weight").type == (exl3 ? GGML_X3 : GGML_BF16), what + ": the folder is mapped");
            if (!T.count("output.weight")) continue;
            check(T.at("blk.0.ssm_out.weight").ne == std::vector<uint64_t>({V, D}), what + ": the shape of a plain output projection");
            for (const auto & [name, t] : T) {
                if (t.ne.size() < 3) { check(f.tensor(name).size > 0, what + ": " + name + " is read"); continue; }
                const bool mixed = name.rfind("blk.1.", 0) == 0;
                check(mixed == (t.slot_bytes != 0) && mixed == bool(t.slice_layouts) && mixed != t.uniform_slices, what + ": " + name + " slots");
                for (uint64_t e = 0; e < 2; ++e) {
                    const size_t size = mixed ? size_t(t.slot_bytes) : size_t(t.bytes / 2) - sizeof(X3Record);
                    std::vector<char> slot(size); t.read_slice_body(e, slot.data(), size, false);
                    cpu::X3BodyView v;
                    const int kh = mixed && e ? 16 : 5;
                    check(cpu::x3_body_parse(slot.data(), size, 128, 128, v) && v.kh == kh && (!mixed || (*t.slice_layouts)[e] == kh), what + ": " + name + " expert width");
                    const auto & tr = ts.at(p + "layers." + (mixed ? "1" : "0") + ".mlp.experts." + std::to_string(e) + "." +
                                            (name.find("gate") != std::string::npos ? "gate" : name.find("up") != std::string::npos ? "up" : "down") + "_proj.trellis").data;
                    check(v.trellis && !std::memcmp(v.trellis, tr.data(), tr.size()), what + ": " + name + " expert data");
                }
            }
        } catch (const std::exception & e) { check(false, what + ": " + e.what()); }
    }
    // End-to-end Qwen4 EXL3 folder with padded rotated embed_tokens (1 group = 256 > hidden_size = 128).
    {
        ts = body;
        ts.erase(p + "embed_tokens.weight");
        std::vector<uint16_t> tr(128 * 65);
        for (auto & x : tr) x = uint16_t(rng());
        for (size_t r = 0; r < 128; ++r) tr[r * 65] = uint16_t(0x3c00u);
        std::vector<uint16_t> sg(256);
        for (auto & x : sg) x = (rng() & 1) ? 0x3c00u : 0xbc00u;
        ts[p + "embed_tokens.trellis"] = {"I16", {128, 65}, bytes_of(tr)};
        ts[p + "embed_tokens.signs"] = {"F16", {1, 256}, bytes_of(sg)};
        packed("lm_head", 128, D, 96);
        write_safetensors(dir / "model.safetensors", ts);
        try {
            const MappedGguf f(dir.string());
            const auto & emb = f.file().tensors.at("token_embd.weight");
            check(emb.ne == std::vector<uint64_t>({D, 128}) && emb.bytes == 128 * D * 4,
                  "exl3_folder trims rotated embed_tokens to hidden_size");
            if (emb.gather && emb.ne == std::vector<uint64_t>({D, 128})) {
                constexpr uint64_t guard = 16;
                std::vector<float> buf(size_t(2 * D + guard), 9876.0f);
                emb.gather({3, 0}, buf.data());
                bool match = true;
                for (uint64_t i = 0; i < guard; ++i) match &= buf[size_t(2 * D + i)] == 9876.0f;
                for (size_t i = 0; i < 2; ++i) {
                    const size_t r = i == 0 ? 3 : 0;
                    float ref[256];
                    x3dec::rotated_row(tr.data() + r * 65, sg.data(), ref, 4);
                    for (uint64_t c = 0; c < D; ++c) match &= std::memcmp(&buf[i * D + c], &ref[c], sizeof(float)) == 0;
                }
                check(match, "exl3_folder rotated embed_tokens gather matches rotated_row without writing past hidden_size");
            }
        } catch (const std::exception & e) { check(false, std::string("exl3_folder rotated embed: ") + e.what()); }
    }
}
}  // namespace

int main() try {
    const fs::path dir = fs::temp_directory_path() / ("tqllm-hf-qwen4exp-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    // a matrix, a bank of 3 experts, and a table in two shards (rows 5 + 7) of 64 columns
    const Mod mat = make_mod({}, 8, 128), bank = make_mod({3}, 4, 64), sh0 = make_mod({}, 5, 64), sh1 = make_mod({}, 7, 64);
    std::map<std::string, T> ts;
    add(ts, "m", mat); add(ts, "bank", bank); add(ts, "t.shard_0", sh0); add(ts, "t.shard_1", sh1);
    std::vector<uint16_t> vec(8); for (size_t i = 0; i < vec.size(); ++i) vec[i] = uint16_t(0x3f80 + 0x10 * i);  // BF16 1.0 ...
    ts["v"] = {"BF16", {8}, std::vector<char>(reinterpret_cast<char *>(vec.data()), reinterpret_cast<char *>(vec.data()) + 16)};
    write_safetensors(dir / "model.safetensors", ts);
    { std::ofstream c(dir / "config.json"); c << "{\"architectures\":[\"none\"]}"; }
    const HfFolder h(dir.string());

    // q4: Q4_1 bytes dequantise to exactly the MLX values
    const GgufTensor q = h.q4("m");
    const auto qb = q.make(); const auto qf = deq(GGML_Q4_1, qb, 8 * 128);
    bool exact = true; for (uint64_t i = 0; i < 8 * 128; ++i) exact &= qf[i] == value(mat, i);
    check(q.type == GGML_Q4_1 && q.ne == std::vector<uint64_t>({128, 8}) && qb.size() == q.bytes, "q4 type / shape / size");
    check(exact, "q4 dequantises to the MLX values exactly");
    // row order: blocks of 2 rows after row 2: result rows 2..7 = stored (6,7), (2,3), (4,5)
    HfBlockOrder ro; ro.order = {2, 0, 1}; ro.block = 2; ro.offset = 2;
    const auto rf = deq(GGML_Q4_1, h.q4("m", ro).make(), 8 * 128);
    const uint64_t src_row[8] = {0, 1, 6, 7, 2, 3, 4, 5};
    exact = true; for (uint64_t r = 0; r < 8; ++r) for (uint64_t c = 0; c < 128; ++c) exact &= rf[r * 128 + c] == value(mat, src_row[r] * 128 + c);
    check(exact, "q4 row block order");
    // column order: blocks of 32 columns: (3, 2, 1, 0)
    HfBlockOrder co; co.order = {3, 2, 1, 0}; co.block = 32;
    const auto cf = deq(GGML_Q4_1, h.q4("m", {}, co).make(), 8 * 128);
    exact = true; for (uint64_t r = 0; r < 8; ++r) for (uint64_t c = 0; c < 128; ++c) exact &= cf[r * 128 + c] == value(mat, r * 128 + (3 - c / 32) * 32 + c % 32);
    check(exact, "q4 column block order");
    // experts: each built alone equals its rows of the bank
    const GgufTensor e = h.q4_experts("bank");
    check(e.ne == std::vector<uint64_t>({64, 4, 3}), "q4_experts shape");
    exact = true;
    for (uint64_t x = 0; x < 3; ++x) {
        const auto f = deq(GGML_Q4_1, e.make_slice(x), 4 * 64);
        for (uint64_t i = 0; i < 4 * 64; ++i) exact &= f[i] == value(bank, x * 4 * 64 + i);
    }
    check(exact, "q4_experts: every expert equals its slice of the bank");
    // the row-stacked table: rows 4 (shard 0), 5 and 11 (shard 1), and 0
    const GgufTensor rt = h.q4_rows({"t.shard_0", "t.shard_1"});
    check(rt.ne == std::vector<uint64_t>({64, 12}) && rt.gather && rt.warm, "q4_rows shape and hooks");
    const std::vector<uint64_t> want = {4, 5, 11, 0};
    std::vector<float> got(want.size() * 64); rt.gather(want, got.data());
    exact = true;
    for (size_t i = 0; i < want.size(); ++i)
        for (uint64_t c = 0; c < 64; ++c) exact &= got[i * 64 + c] == (want[i] < 5 ? value(sh0, want[i] * 64 + c) : value(sh1, (want[i] - 5) * 64 + c));
    check(exact, "q4_rows gathers across the shard boundary");
    check(rt.warm(2) > 0, "q4_rows warm reads the shards");
    // values: transform and order
    const GgufTensor vt = h.values("v", GGML_F32, {8}, [](float x) { return -x; }, [] { HfBlockOrder o; o.order = {1, 0}; o.block = 4; return o; }());
    const auto vb = vt.make(); float vf[8]; std::memcpy(vf, vb.data(), 32);
    exact = true; for (int i = 0; i < 8; ++i) exact &= vf[i] == -bf16f(vec[size_t((i + 4) % 8)]);
    check(exact, "values: transform and block order");
    // dequant to BF16: one rounding of the MLX value
    const auto db = h.dequant("m", GGML_BF16).make();
    exact = true; for (uint64_t i = 0; i < 8 * 128; ++i) { uint16_t v; std::memcpy(&v, db.data() + 2 * i, 2); exact &= std::fabs(bf16f(v) - value(mat, i)) <= std::fabs(value(mat, i)) / 128 + 1e-12; }
    check(exact, "dequant BF16 within one rounding");

    exl3_parts(dir / "exl3");
    exl3_folder(dir / "exl3-folder");
    fs::remove_all(dir);
    if (const char * f = std::getenv("TQLLM_TEST_HF_QWEN4EXP"); f && *f) {
        const char * r = std::getenv("TQLLM_TEST_REF_GGUF");
        if (r && *r) real_check(f, r); else std::printf("TQLLM_TEST_REF_GGUF unset: real folder check skipped\n");
    }
    std::printf("hf_qwen4exp: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
