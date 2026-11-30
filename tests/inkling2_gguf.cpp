// Inkling-2 GGUF adapter (src/models/inkling2/loop/inkling2_gguf.hpp): llama.cpp's inkling2_loop names / layouts -> the
// engine's inkling2-loop view. A synthetic 3-layer file (NVFP4, Q8_0 and Q4_K / Q5_0 experts; sliding and full layers;
// a loop core) checks the key map, every tensor name the engine loads, the gate / up split, the NVFP4 repack, the static
// tap un-flip, the relative-bias transpose, the message-query stacks, the head truncation and the BF16 conversions.
// With FOLDER GGUF arguments it also compares a real file against the checkpoint folder's view (names, shapes, values).
#include "dequant.hpp"
#include "gguf.hpp"
#include "inkling2_gguf.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace tqllm;
static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); ++failures; } } while (0)

static float bf(uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static std::vector<float> values(const GgufFile & f, const GgufTensor & t) {
    const auto b = f.read(t);
    uint64_t n = 1;
    for (auto e : t.ne) n *= e;
    std::vector<float> v(n);
    if (t.type == GGML_F32) std::memcpy(v.data(), b.data(), n * 4);
    else if (t.type == GGML_BF16) for (uint64_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, b.data() + 2 * i, 2); v[i] = bf(h); }
    else if (t.type == GGML_MXFP8) dequantize_host_rows(t.type, b.data(), v.data(), int64_t(n / t.ne[0]), int64_t(t.ne[0]));
    else dequantize_host(t.type, b.data(), v.data(), int64_t(n));
    return v;
}

namespace {
struct Blob {  // tensor bytes in one file; the GgufFile points into it as a real GGUF's directory would
    std::string path; std::vector<char> data; GgufFile f;
    void add(const std::string & n, uint32_t type, std::vector<uint64_t> ne, const std::vector<char> & b) {
        GgufTensor t; t.type = type; t.ne = std::move(ne); t.offset = data.size(); t.bytes = b.size();
        if (gguf_tensor_bytes(t.type, t.ne, n) != t.bytes) { std::fprintf(stderr, "test bug: %s bytes\n", n.c_str()); std::abort(); }
        data.insert(data.end(), b.begin(), b.end());
        f.tensors[n] = t;
    }
    void f32(const std::string & n, std::vector<uint64_t> ne, std::mt19937 & rng) {
        uint64_t k = 1; for (auto e : ne) k *= e;
        std::vector<char> b(k * 4); std::normal_distribution<float> nd(0.f, 1.f);
        for (uint64_t i = 0; i < k; ++i) { float x = bf(uint16_t(0)) + nd(rng); uint32_t u; std::memcpy(&u, &x, 4); u &= 0xffff0000u; std::memcpy(b.data() + 4 * i, &u, 4); }
        add(n, GGML_F32, std::move(ne), b);
    }
    void q8(const std::string & n, std::vector<uint64_t> ne, std::mt19937 & rng) {
        uint64_t k = 1; for (auto e : ne) k *= e;
        std::vector<char> b(k / 32 * 34);
        for (uint64_t blk = 0; blk < k / 32; ++blk) {
            const uint16_t d = float_to_half(0.01f + 0.001f * float(rng() % 100));
            std::memcpy(b.data() + blk * 34, &d, 2);
            for (int j = 0; j < 32; ++j) b[blk * 34 + 2 + j] = char(int8_t(int(rng() % 255) - 127));
        }
        add(n, GGML_Q8_0, std::move(ne), b);
    }
    void nvfp4(const std::string & n, std::vector<uint64_t> ne, std::mt19937 & rng) {
        uint64_t k = 1; for (auto e : ne) k *= e;
        std::vector<char> b(k / 64 * 36);
        for (uint64_t blk = 0; blk < k / 64; ++blk) {
            for (int g = 0; g < 4; ++g) b[blk * 36 + g] = char(0x20 + rng() % 0x30);
            for (int j = 0; j < 32; ++j) b[blk * 36 + 4 + j] = char(rng());
        }
        b[0] = char(0x7F); b[1] = char(0xA8);  // ggml's zero code and a set bit 7: both repack to the 7-bit scale
        add(n, GGML_NVFP4, std::move(ne), b);
    }
    void q4k(const std::string & n, std::vector<uint64_t> ne, std::mt19937 & rng) {
        uint64_t k = 1; for (auto e : ne) k *= e;
        std::vector<char> b(k / 256 * 144);
        for (auto & c : b) c = char(rng());
        for (uint64_t blk = 0; blk < k / 256; ++blk) {
            const uint16_t d = float_to_half(0.002f), dm = float_to_half(0.001f);
            std::memcpy(b.data() + blk * 144, &d, 2); std::memcpy(b.data() + blk * 144 + 2, &dm, 2);
        }
        add(n, GGML_Q4_K, std::move(ne), b);
    }
    void q5_0(const std::string & n, std::vector<uint64_t> ne, std::mt19937 & rng) {
        uint64_t k = 1; for (auto e : ne) k *= e;
        std::vector<char> b(k / 32 * 22);
        for (auto & c : b) c = char(rng());
        for (uint64_t blk = 0; blk < k / 32; ++blk) { const uint16_t d = float_to_half(0.003f); std::memcpy(b.data() + blk * 22, &d, 2); }
        add(n, GGML_Q5_0, std::move(ne), b);
    }
    void write() {
        std::ofstream o(path, std::ios::binary);
        o.write(data.data(), std::streamsize(data.size()));
        f.path = path;
    }
};
}  // namespace

// the tensors Inkling2Model::load reads, by layer kind (inkling2_model.cpp)
static std::vector<std::string> engine_names(int L, const std::string & full, int core0, int core1) {
    std::vector<std::string> n = {"token_embd.weight", "token_embd_norm.weight", "output_norm.weight", "output_res_q.weight", "output.weight",
                                  "loop_msg_q.weight", "loop_msg_kv_q.weight"};
    for (int l = 0; l < L; ++l) {
        const std::string d = "blk." + std::to_string(l) + ".";
        if (l > 0) n.push_back(d + "attn_res_q.weight");
        n.push_back(d + "ffn_res_q.weight");
        if (full[size_t(l)] == '1') {
            for (const char * s : {"attn_q_in_norm", "attn_k_in_norm", "attn_v_in_norm", "attn_k_conv_static", "attn_v_conv_static", "attn_k_conv_proj", "attn_v_conv_proj"})
                n.push_back(d + s + ".weight");
        } else {
            for (const char * s : {"attn_norm", "attn_k_conv", "attn_v_conv"}) n.push_back(d + s + ".weight");
        }
        for (const char * s : {"ffn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_rel", "attn_sink", "attn_q_clip", "attn_rel_clip",
                               "attn_rel_proj", "attn_post_conv", "ffn_post_conv", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"})
            n.push_back(d + s + ".weight");
        n.push_back(d + "exp_probs_b.bias");
        if (l >= core0 && l < core1)
            for (const char * g : {"q_", "k_", "v_", "ffn_"})
                for (const char * w : {"down", "gain", "forget"}) n.push_back(d + "loop_ctrl_" + g + w + ".weight");
    }
    return n;
}

static void synthetic() {
    std::mt19937 rng(11);
    const int L = 3, D = 256, I = 128, E = 2, H = 2, G = 1, HD = 32, DR = 4, EXT = 8, RANK = 4, VP = 40, V = 37, C = G * HD;
    Blob b; b.path = (std::filesystem::temp_directory_path() / "tqllm-inkling2-gguf-test.bin").string();
    GgufFile & f = b.f;
    auto num = [&](const std::string & k, double v) { f.kv["inkling2_loop." + k].num = v; };
    f.kv["general.architecture"].str = "inkling2_loop";
    f.kv["tokenizer.ggml.pre"].str = "inkling2";
    num("block_count", L); num("context_length", 4096); num("embedding_length", D); num("feed_forward_length", I); num("expert_feed_forward_length", I);
    f.kv["inkling2_loop.attention.head_count"].arr = {double(H), double(H), double(H)};
    f.kv["inkling2_loop.attention.head_count_kv"].arr = {double(G), double(G), double(G)};
    num("expert_count", E); num("expert_used_count", 1); num("expert_weights_scale", 8); num("attention.key_length", HD);
    num("attention.sliding_window", 16); num("attention.layer_norm_rms_epsilon", 1e-6); num("attention.qk_clip", 22.6); num("attention.relative_length", DR);
    num("attention.relative_extent", EXT); num("attention.relative_clip", 8); num("attention.log_scale_floor", 8192); num("attention.log_scale_alpha", 0.1);
    num("shortconv.l_cache", 4); num("attn_res.block_size", 1); num("final_logit_softcapping", 30); num("loop.gate_rank", RANK); num("vocab_size", VP);
    num("vocab_size_unpadded", V); num("activation.situ_beta", 4); num("activation.situ_linear_beta", 25); num("loop.start", 1); num("loop.end", 2);
    num("loop.count", 3); num("loop.varying", 0);
    f.kv["inkling2_loop.attention.sliding_window_pattern"].arr = {1, 0, 1};
    b.q8("token_embd.weight", {uint64_t(D), uint64_t(VP)}, rng);
    b.f32("token_embd_norm.weight", {uint64_t(D)}, rng);
    b.f32("output_norm.weight", {uint64_t(D)}, rng);
    b.f32("output_res_query.weight", {uint64_t(D)}, rng);
    b.q8("output.weight", {uint64_t(D), uint64_t(VP)}, rng);
    b.f32("blk.1.loop_msg_query.weight", {uint64_t(D), 4}, rng);
    for (int l = 0; l < L; ++l) {
        const std::string d = "blk." + std::to_string(l) + ".";
        const bool sliding = l != 1;
        if (l > 0) b.f32(d + "attn_res_query.weight", {uint64_t(D)}, rng);
        b.f32(d + "ffn_res_query.weight", {uint64_t(D)}, rng);
        if (sliding) b.f32(d + "attn_norm.weight", {uint64_t(D)}, rng);
        else {
            for (const char * s : {"attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"}) b.f32(d + s + ".weight", {uint64_t(D)}, rng);
            b.q8(d + "attn_k_conv_proj.weight", {uint64_t(D), uint64_t(4 * G)}, rng);
            b.f32(d + "attn_v_conv_proj.weight", {uint64_t(D), uint64_t(4 * G)}, rng);  // F32: dequantised to BF16
        }
        b.f32(d + "attn_k_conv.weight", {4, uint64_t(C)}, rng);
        b.f32(d + "attn_v_conv.weight", {4, uint64_t(C)}, rng);
        b.q8(d + "attn_q.weight", {uint64_t(D), uint64_t(H * HD)}, rng);
        b.q8(d + "attn_k.weight", {uint64_t(D), uint64_t(C)}, rng);
        b.q8(d + "attn_v.weight", {uint64_t(D), uint64_t(C)}, rng);
        b.q8(d + "attn_output.weight", {uint64_t(H * HD), uint64_t(D)}, rng);
        b.q8(d + "attn_gate.weight", {uint64_t(D), uint64_t(H * HD)}, rng);
        b.q8(d + "attn_rel.weight", {uint64_t(D), uint64_t(H * DR)}, rng);
        b.f32(d + "attn_sink_proj.weight", {uint64_t(D), uint64_t(H)}, rng);
        b.f32(d + "attn_rel_bias.weight", {uint64_t(DR), uint64_t(EXT)}, rng);
        b.f32(d + "attn_rel_clip.weight", {uint64_t(DR), uint64_t(H)}, rng);
        b.f32(d + "attn_q_clip.weight", {uint64_t(HD), uint64_t(H)}, rng);
        b.f32(d + "attn_post_conv.weight", {4, uint64_t(D)}, rng);
        b.f32(d + "ffn_post_conv.weight", {4, uint64_t(D)}, rng);
        b.f32(d + "ffn_norm.weight", {uint64_t(D)}, rng);
        b.f32(d + "ffn_gate_inp.weight", {uint64_t(D), uint64_t(E)}, rng);
        b.f32(d + "exp_probs_b.bias", {uint64_t(E)}, rng);
        const std::vector<uint64_t> gu = {uint64_t(D), uint64_t(2 * I), uint64_t(E)}, dn = {uint64_t(I), uint64_t(D), uint64_t(E)};
        if (l == 0) {
            b.nvfp4(d + "ffn_gate_up_exps.weight", gu, rng); b.nvfp4(d + "ffn_down_exps.weight", dn, rng);
            std::vector<char> s(E * 4); const float sc[2] = {0.5f, 0.25f}; std::memcpy(s.data(), sc, 8);
            b.add(d + "ffn_gate_up_exps.scale", GGML_F32, {uint64_t(E)}, s); b.add(d + "ffn_down_exps.scale", GGML_F32, {uint64_t(E)}, s);
        } else if (l == 1) {
            b.q8(d + "ffn_gate_up_exps.weight", gu, rng); b.q8(d + "ffn_down_exps.weight", dn, rng);
        } else {
            b.q4k(d + "ffn_gate_up_exps.weight", gu, rng); b.q5_0(d + "ffn_down_exps.weight", dn, rng);
        }
        if (l == 1)
            for (const char * g : {"q", "k", "v", "ffn"}) {
                b.f32(d + "loop_" + g + "_ctrl_down.weight", {uint64_t(2 * D), uint64_t(RANK)}, rng);
                b.f32(d + "loop_" + g + "_ctrl_gain.weight", {uint64_t(RANK), uint64_t(D)}, rng);
                b.f32(d + "loop_" + g + "_ctrl_forget.weight", {uint64_t(RANK), uint64_t(D)}, rng);
            }
    }
    b.write();
    const GgufFile src = f;  // the llama.cpp view, for value checks
    GgufFile g = f;
    GgufFile native = src;
    bool rejected = false;
    try { inkling2_gguf_adapt(native, InklingExpertLayout::gguf_rows); }
    catch (const std::runtime_error & e) { rejected = std::string(e.what()).find("unsupported native expert format") != std::string::npos; }
    CHECK(rejected, "native layout must reject unsupported experts");
    native = src;
    for (const char * n : {"ffn_gate_up_exps.weight", "ffn_down_exps.weight"})
        native.tensors[std::string("blk.2.") + n] = src.tensors.at(std::string("blk.1.") + n);
    inkling2_gguf_adapt(native, InklingExpertLayout::gguf_rows);
    const auto packed = src.read(src.tensors.at("blk.0.ffn_gate_up_exps.weight"));
    for (const std::string projection : {"gate", "up"}) {
        const std::string dest = "blk.0.ffn_" + projection + "_exps";
        const auto & weight = native.tensors.at(dest + ".weight");
        CHECK(weight.type == GGML_NVFP4 && weight.parts.size() == E, "native expert type and count");
        const auto bytes = native.read(weight);
        const size_t per = packed.size() / (2 * E);
        for (int e = 0; e < E; ++e)
            CHECK(std::memcmp(bytes.data() + e * per, packed.data() + (2 * e + (projection == "up")) * per, per) == 0, "native expert bytes");
        CHECK(native.read(native.tensors.at(dest + ".scale")) == src.read(src.tensors.at("blk.0.ffn_gate_up_exps.scale")), "native scales");
    }
    const auto notes = inkling2_gguf_adapt(g);
    CHECK(g.str("general.architecture") == "inkling2-loop", "arch");
    CHECK(g.str("tokenizer.ggml.pre") == "inkling2", "tokenizer keys kept");
    const std::string A = "inkling2-loop.";
    CHECK(g.num(A + "attention.head_count") == H && g.num(A + "attention.head_count_kv") == G, "head counts (arrays -> scalars)");
    CHECK(g.num(A + "expert_gate_softcap") == 4 && g.num(A + "expert_up_softcap") == 25, "softcaps from situ_beta / situ_linear_beta");
    CHECK(g.num(A + "loop.core_start") == 1 && g.num(A + "loop.core_end") == 2 && g.num(A + "loop.num_passes") == 3, "loop keys");
    CHECK(g.num(A + "output_vocab_size") == V && g.num(A + "vocab_size") == VP, "vocab keys");
    CHECK(g.str(A + "attention.full_layers") == "010", "full_layers %s", g.str(A + "attention.full_layers").c_str());
    const auto names = engine_names(L, "010", 1, 2);
    for (const auto & n : names) CHECK(g.tensors.count(n), "missing engine tensor %s", n.c_str());
    CHECK(g.tensors.size() == names.size(), "extra tensors: %zu vs %zu", g.tensors.size(), names.size());
    {   // the head keeps the unpadded vocabulary's rows, as stored
        const auto & t = g.tensors.at("output.weight");
        CHECK(t.type == GGML_Q8_0 && t.ne[1] == uint64_t(V), "output rows");
        const auto a = values(g, t), s = values(src, src.tensors.at("output.weight"));
        CHECK(std::memcmp(a.data(), s.data(), a.size() * 4) == 0, "output values");
    }
    {   // message queries: layer rows (q, k, v, ffn) -> q stack (q, ffn), kv stack (k, v)
        const auto m = values(src, src.tensors.at("blk.1.loop_msg_query.weight"));
        const auto q = values(g, g.tensors.at("loop_msg_q.weight")), kv = values(g, g.tensors.at("loop_msg_kv_q.weight"));
        CHECK(q.size() == size_t(2 * D) && kv.size() == size_t(2 * D), "msg sizes");
        CHECK(!std::memcmp(&q[0], &m[0], D * 4) && !std::memcmp(&q[D], &m[3 * D], D * 4), "msg q rows");
        CHECK(!std::memcmp(&kv[0], &m[D], D * 4) && !std::memcmp(&kv[D], &m[2 * D], D * 4), "msg kv rows");
    }
    {   // full layer: static taps [4][C], row 0 = tap 3 of the GGUF's [C][4]
        const auto s = values(src, src.tensors.at("blk.1.attn_k_conv.weight")), t = values(g, g.tensors.at("blk.1.attn_k_conv_static.weight"));
        CHECK(g.tensors.at("blk.1.attn_k_conv_static.weight").ne == std::vector<uint64_t>({uint64_t(C), 4}), "static shape");
        bool ok = true;
        for (int c = 0; c < C; ++c) for (int j = 0; j < 4; ++j) ok &= t[size_t(j) * C + c] == s[size_t(c) * 4 + 3 - j];
        CHECK(ok, "static taps un-flip");
        CHECK(!std::memcmp(values(g, g.tensors.at("blk.0.attn_k_conv.weight")).data(), values(src, src.tensors.at("blk.0.attn_k_conv.weight")).data(), C * 16),
              "sliding taps as stored");
    }
    {   // relative bias [ext][d_rel] F32 -> [d_rel][ext] BF16 (exact for BF16-valued F32)
        const auto s = values(src, src.tensors.at("blk.2.attn_rel_bias.weight"));
        const auto & tt = g.tensors.at("blk.2.attn_rel_proj.weight");
        const auto t = values(g, tt);
        CHECK(tt.type == GGML_BF16 && tt.ne == std::vector<uint64_t>({uint64_t(EXT), uint64_t(DR)}), "rel proj type / shape");
        bool ok = true;
        for (int e = 0; e < EXT; ++e) for (int k = 0; k < DR; ++k) ok &= t[size_t(k) * EXT + e] == s[size_t(e) * DR + k];
        CHECK(ok, "rel proj transpose");
    }
    for (const char * n : {"blk.0.attn_q_clip.weight", "blk.0.attn_rel_clip.weight", "blk.0.ffn_gate_inp.weight", "blk.1.loop_ctrl_ffn_down.weight",
                           "blk.1.loop_ctrl_q_gain.weight", "blk.1.attn_v_conv_proj.weight"}) {
        const auto & t = g.tensors.at(n);
        CHECK(t.type == GGML_BF16, "%s not BF16", n);
    }
    CHECK(values(g, g.tensors.at("blk.1.loop_ctrl_q_gain.weight")) == values(src, src.tensors.at("blk.1.loop_q_ctrl_gain.weight")), "ctrl gain values");
    {   // NVFP4 experts: gate = rows 0 .. I, up = rows I .. 2 I of each expert; values = ggml dequant x the expert's .scale, the codes as stored
        const auto s = values(src, src.tensors.at("blk.0.ffn_gate_up_exps.weight"));
        const auto & tg = g.tensors.at("blk.0.ffn_gate_exps.weight"), & tu = g.tensors.at("blk.0.ffn_up_exps.weight");
        CHECK(tg.type == GGML_NVFP4G && tg.ne == std::vector<uint64_t>({uint64_t(D), uint64_t(I), uint64_t(E)}), "nvfp4 gate type / shape");
        const auto vg = values(g, tg), vu = values(g, tu);
        const float sc[2] = {0.5f, 0.25f};
        bool ok = true;
        for (int e = 0; e < E; ++e)
            for (int r = 0; r < I; ++r)
                for (int c = 0; c < D; ++c) {
                    const size_t i = (size_t(e) * I + r) * D + c;
                    ok &= vg[i] == s[(size_t(e) * 2 * I + r) * D + c] * sc[e] && vu[i] == s[(size_t(e) * 2 * I + I + r) * D + c] * sc[e];
                }
        CHECK(ok, "nvfp4 gate / up values");
        const auto & td = g.tensors.at("blk.0.ffn_down_exps.weight");
        const auto vd = values(g, td), sd = values(src, src.tensors.at("blk.0.ffn_down_exps.weight"));
        ok = vd.size() == sd.size();
        for (size_t i = 0; ok && i < vd.size(); ++i) ok &= vd[i] == sd[i] * sc[i / (size_t(D) * I)];
        CHECK(ok, "nvfp4 down values");
        const auto slice = tg.make_slice(1), whole = g.read(tg);
        CHECK(slice.size() * E == whole.size() && !std::memcmp(slice.data(), whole.data() + slice.size(), slice.size()), "make_slice == make");
    }
    {   // Q8_0 experts as stored, gate / up rows split
        const auto & tu = g.tensors.at("blk.1.ffn_up_exps.weight");
        CHECK(tu.type == GGML_Q8_0 && tu.ne == std::vector<uint64_t>({uint64_t(D), uint64_t(I), uint64_t(E)}), "q8 up type / shape");
        const auto s = values(src, src.tensors.at("blk.1.ffn_gate_up_exps.weight")), u = values(g, tu);
        bool ok = true;
        for (int e = 0; e < E; ++e) ok &= !std::memcmp(&u[size_t(e) * I * D], &s[(size_t(e) * 2 * I + I) * D], size_t(I) * D * 4);
        CHECK(ok, "q8 up rows");
    }
    {   // other expert types: requantised to NVFP4G, reported
        const auto & t = g.tensors.at("blk.2.ffn_gate_exps.weight");
        CHECK(t.type == GGML_NVFP4G, "q4_k gate -> nvfp4g");
        const auto s = values(src, src.tensors.at("blk.2.ffn_gate_up_exps.weight")), v = values(g, t);
        double se = 0, ss = 0;
        for (int e = 0; e < E; ++e)
            for (size_t i = 0; i < size_t(I) * D; ++i) { const double x = s[size_t(e) * 2 * I * D + i], y = v[size_t(e) * I * D + i]; se += (x - y) * (x - y); ss += x * x; }
        std::printf("Q4_K -> NVFP4G requant: relative RMS error %.3f\n", std::sqrt(se / ss));
        CHECK(std::sqrt(se / ss) < 0.15, "requant error %.3f", std::sqrt(se / ss));
        bool noted = false;
        for (const auto & n : notes) noted |= n.find("blk.2.ffn_gate_up_exps.weight: Q4_K requantised") == 0;
        CHECK(noted, "requant note");
    }
    {   // what the engine cannot take: a varying loop, layers with different head counts, a missing tensor
        GgufFile v = f; v.kv["inkling2_loop.loop.varying"].num = 1;
        bool threw = false; try { inkling2_gguf_adapt(v); } catch (const std::exception &) { threw = true; } CHECK(threw, "varying loop accepted");
        GgufFile h = f; h.kv["inkling2_loop.attention.head_count"].arr[1] = 3;
        threw = false; try { inkling2_gguf_adapt(h); } catch (const std::exception &) { threw = true; } CHECK(threw, "mixed head counts accepted");
        GgufFile m = f; m.tensors.erase("blk.2.attn_rel_clip.weight");
        std::string what;
        try { inkling2_gguf_adapt(m); } catch (const std::exception & e) { what = e.what(); }
        CHECK(what.find("blk.2.attn_rel_clip.weight") != std::string::npos, "missing tensor not named: %s", what.c_str());
    }
    std::filesystem::remove(b.path);
}

static void repack_helpers() {
    std::mt19937 rng(3);
    const size_t C = 1152;
    std::vector<uint8_t> src(C / 64 * 36), dst(C / 128 * 76);
    for (auto & x : src) x = uint8_t(rng());
    for (size_t b = 0; b < C / 64; ++b) for (int g = 0; g < 4; ++g) src[b * 36 + g] = uint8_t(rng() % 0x80);
    src[0] = 0x7F; src[1] = 0xFF;
    inkling2_nvfp4_row_to_nvfp4g(src.data(), 1.0f, dst.data(), C);
    std::vector<float> a(C), b(C);
    dequantize_host(GGML_NVFP4, src.data(), a.data(), int64_t(C));
    dequantize_host(GGML_NVFP4G, dst.data(), b.data(), int64_t(C));
    CHECK(a == b, "NVFP4 -> NVFP4G values differ");
    float g; std::memcpy(&g, dst.data(), 4);
    CHECK(g == 1.0f && dst[4] == 0 && dst[5] == 0, "global / masked scales");
    std::vector<float> x(256);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : x) v = nd(rng);
    std::vector<uint8_t> q(2 * 76);
    inkling2_f32_row_to_nvfp4g(x.data(), q.data(), 256);
    std::vector<float> y(256);
    dequantize_host(GGML_NVFP4G, q.data(), y.data(), 256);
    double se = 0, ss = 0;
    for (int i = 0; i < 256; ++i) { se += double(x[size_t(i)] - y[size_t(i)]) * (x[size_t(i)] - y[size_t(i)]); ss += double(x[size_t(i)]) * x[size_t(i)]; }
    std::printf("F32 -> NVFP4G: relative RMS error %.3f (gaussian)\n", std::sqrt(se / ss));
    CHECK(std::sqrt(se / ss) < 0.12, "gaussian requant error");
    std::vector<float> z(256, 0.f), zz(256, 1.f);
    inkling2_f32_row_to_nvfp4g(z.data(), q.data(), 256);
    dequantize_host(GGML_NVFP4G, q.data(), zz.data(), 256);
    CHECK(zz == z, "zero row");
}

// a real GGUF against the checkpoint folder's view: same engine names and shapes; values close (the GGUF's dense weights
// and experts were requantised by llama.cpp, so only norms / F32 vectors are expected bit-equal)
static void compare_real(const std::string & folder, const std::string & gguf) {
    const GgufFile a = gguf_open(folder);
    GgufFile b = gguf_open(gguf);
    for (const auto & n : inkling2_gguf_adapt(b)) std::printf("note: %s\n", n.c_str());
    int L = int(a.num("inkling2-loop.block_count"));
    for (const char * k : {"block_count", "embedding_length", "expert_feed_forward_length", "expert_count", "expert_used_count", "expert_weights_scale",
                           "expert_gate_softcap", "expert_up_softcap", "attention.head_count", "attention.head_count_kv", "attention.key_length",
                           "attention.sliding_window", "attention.qk_clip", "attention.relative_length", "attention.relative_extent", "attention.relative_clip",
                           "attention.log_scale_floor", "attention.log_scale_alpha", "shortconv.l_cache", "attn_res.block_size", "final_logit_softcapping",
                           "loop.core_start", "loop.core_end", "loop.num_passes", "loop.gate_rank", "vocab_size", "output_vocab_size"}) {
        const double x = a.num(std::string("inkling2-loop.") + k), y = b.num(std::string("inkling2-loop.") + k);
        CHECK(std::fabs(x - y) <= 1e-6 * std::fabs(x), "key %s: folder %g, GGUF %g", k, x, y);
    }
    CHECK(a.str("inkling2-loop.attention.full_layers") == b.str("inkling2-loop.attention.full_layers"), "full_layers");
    const auto names = engine_names(L, a.str("inkling2-loop.attention.full_layers"), int(a.num("inkling2-loop.loop.core_start")), int(a.num("inkling2-loop.loop.core_end")));
    for (const auto & n : names) {
        if (!a.tensors.count(n) || !b.tensors.count(n)) { CHECK(false, "%s missing (folder %d, GGUF %d)", n.c_str(), int(a.tensors.count(n)), int(b.tensors.count(n))); continue; }
        const auto & ta = a.tensors.at(n), & tb = b.tensors.at(n);
        uint64_t na = 1, nb = 1;
        for (auto e : ta.ne) na *= e;
        for (auto e : tb.ne) nb *= e;
        CHECK(na == nb && ta.ne.back() == tb.ne.back(), "%s shape folder %s GGUF %s", n.c_str(), gguf_shape_string(ta).c_str(), gguf_shape_string(tb).c_str());
        if (na != nb) continue;
        const bool big = na > (uint64_t(1) << 26);  // experts / embedding / head: one expert's or 1M values' worth
        std::vector<float> va, vb;
        if (n.find("_exps.") != std::string::npos) {
            const auto sa = ta.make_slice ? ta.make_slice(0) : std::vector<char>(), sb = tb.make_slice ? tb.make_slice(0) : std::vector<char>();
            const uint64_t per = ta.ne[0] * ta.ne[1];
            va.resize(per); vb.resize(per);
            if (ta.type == GGML_MXFP8) dequantize_host_rows(ta.type, sa.data(), va.data(), int64_t(ta.ne[1]), int64_t(ta.ne[0]));
            else dequantize_host(ta.type, sa.data(), va.data(), int64_t(per));
            if (!tb.make_slice) {  // Q8_0 parts: expert 0 = part 0
                GgufTensor p = tb.parts.front(); p.type = tb.type; p.ne = {tb.ne[0], tb.ne[1]};
                const auto bb = b.read(p);
                dequantize_host(tb.type, bb.data(), vb.data(), int64_t(per));
            } else dequantize_host(tb.type, sb.data(), vb.data(), int64_t(per));
        } else if (big) {
            continue;
        } else {
            va = values(a, ta); vb = values(b, tb);
        }
        double se = 0, ss = 0, mx = 0;
        for (size_t i = 0; i < va.size(); ++i) { const double d = double(va[i]) - vb[i]; se += d * d; ss += double(va[i]) * va[i]; mx = std::max(mx, std::fabs(d)); }
        const double rel = ss > 0 ? std::sqrt(se / ss) : std::sqrt(se);
        const bool exact = se == 0;
        if (!exact || n.find("blk.0.") == 0 || n.find("blk.") != 0) std::printf("%-40s %-10s %-10s %s rel RMS %.2e max %.2e\n", n.c_str(), gguf_shape_string(tb).c_str(),
                                                                               std::to_string(tb.type).c_str(), exact ? "EXACT" : "     ", rel, mx);
        CHECK(rel < 0.2, "%s differs: relative RMS %.3f (a mapping bug, not rounding)", n.c_str(), rel);
    }
}

static void check_native_file(const std::string & path) {
    auto f = gguf_open(path);
    inkling2_gguf_adapt(f, InklingExpertLayout::gguf_rows);
    int nvfp4 = 0, q8 = 0;
    for (int l = 0; l < int(f.num("inkling2-loop.block_count")); ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".ffn_";
        for (const char * proj : {"gate", "up", "down"}) {
            const auto & w = f.tensors.at(prefix + proj + "_exps.weight");
            CHECK(w.parts.size() == w.ne.at(2), "native expert slice count");
            const auto bytes = gguf_tensor_bytes(w.type, {w.ne[0], w.ne[1]}, proj);
            for (const auto & part : w.parts) CHECK(part.bytes == bytes, "native expert slice length");
            if (w.type == GGML_NVFP4) ++nvfp4;
            else if (w.type == GGML_Q8_0) ++q8;
            else CHECK(false, "unexpected native expert type");
        }
    }
    std::printf("Native expert matrices: %d NVFP4, %d Q8_0\n", nvfp4, q8);
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    repack_helpers();
    synthetic();
    if (argc == 2) check_native_file(argv[1]);
    if (argc == 3) compare_real(argv[1], argv[2]);
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("inkling2 GGUF adapter: OK\n");
    return 0;
}
