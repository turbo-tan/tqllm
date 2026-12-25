// DeepSeek-V4.1 host unit tests (no CUDA, cross-platform, unconditional checks even under -DNDEBUG):
//   1. GGUF core extensions: uint64/int64 metadata > 2^53 & > 2^63, type-43 (Unsloth MXFP8 vs raw F8_E4M3 vs
//      ambiguous 64B slot vs truncated), GGML_MXFP4 decoding + multi-shard gguf_expert_slice preservation.
//   2. Schema validation: valid 2-shard DS4.1 fixture passes; missing tensor, rope_dim > indexer_head_dim,
//      negative compress_ratio, zero sliding_window, head_count_kv != 1, and engram.layers dialect rejected.
//   3. Engram independent oracle: analytical hash with >2^53 uint64 multiplier + MXFP8_BLK decoded values.
//   4. Tokenizer joyai-llm / deepseek3: exact token IDs for digits, .py, U+200D ZWJ prefix, and reload mode reset.
//   5. CPU reference independent oracle & parity: analytical 1-layer K=1/clamp=0 check, 2-shard MXFP4 routed experts,
//      sequence vs incremental ring-buffer parity in both Reference (FP8/FP4) and None (FP32) modes, exception safety.
#include "dequant.hpp"
#include "ds41_config.hpp"
#include "ds41_cpu_ref.hpp"
#include "ds41_engram.hpp"
#include "gguf.hpp"
#include "moe.hpp"
#include "platform/os_file.hpp"
#include "tqllm/tokenizer.hpp"

#ifdef DS41_TEST_CUDA
#include "cuda_runtime.h"
#include "device_caps.hpp"
#include "ds41_cuda_impl.hpp"
#include "ds41_split.hpp"
#include "engine.hpp"
#include "prefill_observer.hpp"
#include "stream_stall.hpp"
#include <atomic>
#include <future>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

#ifdef DS41_TEST_CUDA
#ifdef DS41_TEST_CUDA
int ds41_cuda_serve_tests(const std::string &iq_path);  // ds41_cuda_serve.cpp
int ds41_cuda_candidate_stride_test(const GgufFile &g, const Ds41Config &cfg, Model *split = nullptr);
int ds41_cuda_split_verify_test(Model &model, const Ds41Config &cfg);
#endif
#endif

namespace {

int g_failures = 0;
void check(bool ok, const std::string & what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_failures;
    }
}

template <class Fn>
void check_throws(Fn && fn, const std::string & what) {
    bool threw = false;
    try { fn(); } catch (const std::exception &) { threw = true; }
    check(threw, "expected exception: " + what);
}

// Compact direct byte-writing GGUF v3 fixture builder (mirrors tests/tokenizer_bpe.cpp).
struct GgufBuilder {
    std::string kv_buf;
    uint64_t n_kv = 0;
    uint32_t align = 32;
    struct TensorRec { std::string name; uint32_t type; std::vector<uint64_t> ne; std::vector<uint8_t> data; };
    std::vector<TensorRec> tensors;

    template <class T> static void put(std::string & s, T v) { s.append(reinterpret_cast<const char *>(&v), sizeof(v)); }
    static void put_str(std::string & s, const std::string & x) { put<uint64_t>(s, x.size()); s += x; }

    void kv_str(const std::string & k, const std::string & v) { put_str(kv_buf, k); put<uint32_t>(kv_buf, 8); put_str(kv_buf, v); ++n_kv; }
    void kv_u32(const std::string & k, uint32_t v) { put_str(kv_buf, k); put<uint32_t>(kv_buf, 4); put<uint32_t>(kv_buf, v); ++n_kv; }
    void kv_i32(const std::string & k, int32_t v) { put_str(kv_buf, k); put<uint32_t>(kv_buf, 5); put<int32_t>(kv_buf, v); ++n_kv; }
    void kv_f32(const std::string & k, float v) { put_str(kv_buf, k); put<uint32_t>(kv_buf, 6); put<float>(kv_buf, v); ++n_kv; }
    void kv_bool(const std::string & k, bool v) { put_str(kv_buf, k); put<uint32_t>(kv_buf, 7); put<uint8_t>(kv_buf, v ? 1 : 0); ++n_kv; }
    void kv_u64(const std::string & k, uint64_t v) { put_str(kv_buf, k); put<uint32_t>(kv_buf, 10); put<uint64_t>(kv_buf, v); ++n_kv; }
    void kv_i64(const std::string & k, int64_t v) { put_str(kv_buf, k); put<uint32_t>(kv_buf, 11); put<int64_t>(kv_buf, v); ++n_kv; }
    template <class T>
    void kv_arr(const std::string & k, uint32_t et, const std::vector<T> & v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9); put<uint32_t>(kv_buf, et); put<uint64_t>(kv_buf, v.size());
        for (const auto & x : v) put<T>(kv_buf, x);
        ++n_kv;
    }
    void kv_strs(const std::string & k, const std::vector<std::string> & v) {
        put_str(kv_buf, k); put<uint32_t>(kv_buf, 9); put<uint32_t>(kv_buf, 8); put<uint64_t>(kv_buf, v.size());
        for (const auto & x : v) put_str(kv_buf, x);
        ++n_kv;
    }
    void add_raw(const std::string & name, uint32_t type, std::vector<uint64_t> ne, std::vector<uint8_t> data) {
        tensors.push_back({name, type, std::move(ne), std::move(data)});
    }
    void add_f32(const std::string & name, std::vector<uint64_t> ne, const std::vector<float> & vals) {
        std::vector<uint8_t> b(vals.size() * sizeof(float));
        std::memcpy(b.data(), vals.data(), b.size());
        add_raw(name, GGML_F32, std::move(ne), std::move(b));
    }

    void write(const std::string & path, size_t truncate_tail_bytes = 0) const {
        std::string hdr = "GGUF";
        put<uint32_t>(hdr, 3);
        put<uint64_t>(hdr, tensors.size());
        put<uint64_t>(hdr, n_kv);
        hdr += kv_buf;
        uint64_t off = 0;
        std::vector<uint64_t> offs;
        for (const auto & t : tensors) {
            off = (off + align - 1) / align * align;
            offs.push_back(off);
            put_str(hdr, t.name);
            put<uint32_t>(hdr, uint32_t(t.ne.size()));
            for (uint64_t d : t.ne) put<uint64_t>(hdr, d);
            put<uint32_t>(hdr, t.type);
            put<uint64_t>(hdr, off);
            off += t.data.size();
        }
        const uint64_t data_start = (hdr.size() + align - 1) / align * align;
        hdr.resize(static_cast<size_t>(data_start), '\0');
        std::string payload;
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (payload.size() < offs[i]) payload.resize(static_cast<size_t>(offs[i]), '\0');
            payload.append(reinterpret_cast<const char *>(tensors[i].data.data()), tensors[i].data.size());
        }
        if (truncate_tail_bytes > 0 && payload.size() > truncate_tail_bytes) {
            payload.resize(payload.size() - truncate_tail_bytes);
        }
        std::ofstream out(path, std::ios::binary);
        out.write(hdr.data(), std::streamsize(hdr.size()));
        out.write(payload.data(), std::streamsize(payload.size()));
        if (!out) throw std::runtime_error("failed writing " + path);
    }
};

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.12f) {
    std::vector<float> out(n);
    uint64_t s = static_cast<uint64_t>(seed) * 6364136223846793005ull + 1442695040888963407ull;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const int32_t r = int32_t((s >> 33) & 0xFFFFu) - 32768;
        out[i] = float(r) / 32768.0f * scale;
    }
    return out;
}

// Encode a 32-element MXFP4 block: scale e = 128 + log2_d, nibbles lo[0..15], hi[16..31].
std::vector<uint8_t> make_mxfp4_block(uint8_t e, uint8_t lo_nib, uint8_t hi_nib) {
    std::vector<uint8_t> blk(17);
    blk[0] = e;
    const uint8_t packed = static_cast<uint8_t>((hi_nib << 4) | (lo_nib & 0x0Fu));
    std::fill(blk.begin() + 1, blk.end(), packed);
    return blk;
}

void test_gguf_core_types(const std::string & dir) {
    // 1. 64-bit unsigned/signed metadata > 2^53 and > 2^63
    {
        GgufBuilder b;
        const uint64_t big_u = (uint64_t(1) << 63) + 12345ull;
        const uint64_t big_53 = (uint64_t(1) << 54) + 77ull;
        const int64_t big_neg = -(int64_t(1) << 55) - 33ll;
        b.kv_u64("test.u64_hi", big_u);
        b.kv_i64("test.i64_neg", big_neg);
        b.kv_arr<uint64_t>("test.u64_arr", 10, {big_53, big_u});
        b.kv_arr<int64_t>("test.i64_arr", 11, {big_neg, 42});
        b.kv_arr<float>("test.f32_arr", 6, {1.5f, 2.5f});
        const std::string p = dir + "/meta64.gguf";
        b.write(p);
        const GgufFile g = gguf_open(p);
        check(g.num("test.u64_hi") > 0.0, "uint64 >= 2^63 must stay positive in double num");
        check(g.num("test.i64_neg") < 0.0, "int64 negative scalar preserved");
        check(g.kv.at("test.u64_arr").uarr == std::vector<uint64_t>({big_53, big_u}), "exact uarr > 2^53 and > 2^63");
        check(g.kv.at("test.i64_arr").iarr == std::vector<int64_t>({big_neg, 42}), "exact iarr");
        check(g.kv.at("test.f32_arr").iarr.empty() && g.kv.at("test.f32_arr").uarr.empty(), "f32 array must not populate iarr/uarr");
    }

    // 2. Type 43: small raw F8_E4M3 in 64B-aligned slot stays raw F8_E4M3 (not silently flipped to MXFP8!)
    {
        GgufBuilder b;
        b.align = 64;
        b.kv_u32("general.alignment", 64);
        std::vector<uint8_t> raw(32, 0x38u);  // E4M3 0x38 = +1.0
        b.add_raw("raw_fp8.weight", GGML_F8_E4M3, {32, 1}, raw);
        b.add_f32("next.weight", {4}, {1.f, 2.f, 3.f, 4.f});
        const std::string p = dir + "/raw43.gguf";
        b.write(p);
        const GgufFile g = gguf_open(p);
        const auto & t = g.tensors.at("raw_fp8.weight");
        check(t.type == GGML_F8_E4M3 && t.bytes == 32, "ambiguous 64B slot without Unsloth hint stays GGML_F8_E4M3");
        std::vector<float> dec(32);
        const auto bytes = g.read(t);
        dequantize_host(t.type, bytes.data(), dec.data(), 32);
        check(dec[0] == 1.0f && dec[31] == 1.0f, "raw F8_E4M3 decodes 0x38 to 1.0");
    }

    // 3. Type 43 with Unsloth metadata decodes as GGML_MXFP8_BLK; truncated Unsloth type-43 throws!
    {
        GgufBuilder b;
        b.kv_str("general.quantized_by", "Unsloth");
        std::vector<uint8_t> mx(33);
        mx[0] = 128;  // scale 2^(128-127) = 2.0
        for (int i = 0; i < 32; ++i) mx[1 + size_t(i)] = (i & 1) ? 0xB8u : 0x38u;  // -1.0 and +1.0
        b.add_raw("mx.weight", GGML_F8_E4M3, {32, 1}, mx);
        const std::string p_ok = dir + "/unsloth43_ok.gguf";
        b.write(p_ok);
        const GgufFile g = gguf_open(p_ok);
        const auto & t = g.tensors.at("mx.weight");
        check(t.type == GGML_MXFP8_BLK && t.bytes == 33, "Unsloth type-43 resolves to GGML_MXFP8_BLK");
        std::vector<float> dec(32);
        const auto bytes = g.read(t);
        dequantize_host(t.type, bytes.data(), dec.data(), 32);
        check(dec[0] == 2.0f && dec[1] == -2.0f, "MXFP8_BLK decodes 2.0 / -2.0 exactly");

        const std::string p_trunc = dir + "/unsloth43_trunc.gguf";
        b.write(p_trunc, /*truncate_tail_bytes=*/1);
        check_throws([&]() { (void)gguf_open(p_trunc); }, "truncated Unsloth type-43 MXFP8 rejected");

        // Secondary split shard (neither general.quantized_by nor general.alignment on shard 2, matching gguf-py writer!)
        // with small ambiguous 64B-aligned type-43 MXFP8 must inherit BOTH alignment (64) and Unsloth hint from shard 0.
        const std::string sp1 = dir + "/unsloth_split-00001-of-00002.gguf";
        const std::string sp2 = dir + "/unsloth_split-00002-of-00002.gguf";
        GgufBuilder u1, u2;
        u1.align = 64; u2.align = 64;
        u1.kv_str("general.quantized_by", "Unsloth");
        u1.kv_u32("general.alignment", 64);
        u1.kv_u32("split.no", 0); u1.kv_u32("split.count", 2); u1.kv_u32("split.tensors.count", 2);
        u2.kv_u32("split.no", 1); u2.kv_u32("split.count", 2);
        u2.add_raw("mx2.weight", GGML_F8_E4M3, {32, 1}, mx);
        u2.add_f32("pad.weight", {4}, {1.f, 2.f, 3.f, 4.f});
        u1.write(sp1); u2.write(sp2);
        const GgufFile gs = gguf_open(sp1);
        const auto & t2 = gs.tensors.at("mx2.weight");
        check(t2.type == GGML_MXFP8_BLK && t2.bytes == 33, "secondary split shard inherits alignment + Unsloth type-43 (gguf_open)");
        {
            std::vector<float> dec_m(32);
            const auto raw_m = gs.read(t2);
            dequantize_host(t2.type, raw_m.data(), dec_m.data(), 32);
            check(dec_m[0] == 2.0f && dec_m[1] == -2.0f, "gguf_open inherited-alignment MXFP8_BLK decodes 2.0 / -2.0");
        }
        // Opening shard 2 directly via gguf_open_shard (used by MappedGguf) must inherit alignment + dialect identically!
        const GgufFile gsh = gguf_open_shard(sp2);
        const auto & t2_sh = gsh.tensors.at("mx2.weight");
        check(gsh.alignment == 64 && t2_sh.type == GGML_MXFP8_BLK && t2_sh.bytes == 33,
              "secondary split shard resolves alignment + Unsloth type-43 via gguf_open_shard");
        std::vector<float> dec_sh(32);
        const auto raw_sh = gsh.read(t2_sh);
        dequantize_host(t2_sh.type, raw_sh.data(), dec_sh.data(), 32);
        check(dec_sh[0] == 2.0f && dec_sh[1] == -2.0f, "gguf_open_shard MXFP8_BLK decodes 2.0 / -2.0");

        // Untagged file with a decisive 2048-elem MXFP8 tensor + an ambiguous 32-elem MXFP8 tensor at 64B alignment:
        // file-level type-43 resolution must decode BOTH as GGML_MXFP8_BLK!
        GgufBuilder umix;
        umix.align = 64;
        umix.kv_u32("general.alignment", 64);
        std::vector<uint8_t> mx_big(64 * 33, 0x38u);
        for (size_t blk = 0; blk < 64; ++blk) mx_big[blk * 33] = 127;
        umix.add_raw("small.weight", GGML_F8_E4M3, {32, 1}, mx);
        umix.add_raw("big.weight", GGML_F8_E4M3, {2048, 1}, mx_big);
        const std::string p_mix = dir + "/untagged_mix43.gguf";
        umix.write(p_mix);
        const GgufFile gmix = gguf_open(p_mix);
        check(gmix.tensors.at("big.weight").type == GGML_MXFP8_BLK &&
              gmix.tensors.at("small.weight").type == GGML_MXFP8_BLK,
              "untagged file resolves mixed large+small type-43 tensors consistently as MXFP8_BLK");

        // Untagged truncated 1024-elem MXFP8 (1055 B < 1056 B, > 1024 B raw_aligned) must throw, not decode as raw E4M3!
        GgufBuilder utrunc;
        std::vector<uint8_t> mx1k(32 * 33, 0x38u);
        for (size_t blk = 0; blk < 32; ++blk) mx1k[blk * 33] = 127;
        utrunc.add_raw("trunc1k.weight", GGML_F8_E4M3, {1024, 1}, mx1k);
        const std::string p_utrunc = dir + "/untagged_trunc43.gguf";
        utrunc.write(p_utrunc, /*truncate_tail_bytes=*/1);
        check_throws([&]() { (void)gguf_open(p_utrunc); }, "untagged truncated 1024-elem type-43 MXFP8 rejected");
    }

    // 4. GGML_MXFP4 decoding + 2-shard gguf_expert_slice backing-file preservation!
    {
        // Shard 1 has 0 tensors; shard 2 holds 2 MXFP4 experts [32, 1, 2] with distinct known values.
        const std::string p1 = dir + "/mxfp4-00001-of-00002.gguf";
        const std::string p2 = dir + "/mxfp4-00002-of-00002.gguf";
        GgufBuilder s1, s2;
        s1.kv_u32("split.no", 0); s1.kv_u32("split.count", 2); s1.kv_u32("split.tensors.count", 1);
        s2.kv_u32("split.no", 1); s2.kv_u32("split.count", 2);
        // Expert 0: e=128 (d=1.0), lo=2 (kval=+2), hi=10 (kval=-2)
        // Expert 1: e=129 (d=2.0), lo=3 (kval=+3 -> 6.0), hi=12 (kval=-4 -> -8.0)
        auto e0 = make_mxfp4_block(128, 2, 10);
        auto e1 = make_mxfp4_block(129, 3, 12);
        std::vector<uint8_t> both;
        both.insert(both.end(), e0.begin(), e0.end());
        both.insert(both.end(), e1.begin(), e1.end());
        s2.add_raw("blk.0.ffn_gate_exps.weight", GGML_MXFP4, {32, 1, 2}, both);
        s1.write(p1); s2.write(p2);

        const GgufFile g = gguf_open(p1);
        const auto & full = g.tensors.at("blk.0.ffn_gate_exps.weight");
        const GgufTensor sl0 = gguf_expert_slice(full, 0, "blk.0.ffn_gate_exps.weight");
        const GgufTensor sl1 = gguf_expert_slice(full, 1, "blk.0.ffn_gate_exps.weight");
        check(sl0.file == p2 && sl1.file == p2, "gguf_expert_slice preserves backing shard file");
        check(sl1.offset - sl0.offset == 17, "MXFP4 expert stride is 17 bytes");
        std::vector<float> d0(32), d1(32);
        const auto r0 = g.read(sl0), r1 = g.read(sl1);
        dequantize_host(sl0.type, r0.data(), d0.data(), 32);
        dequantize_host(sl1.type, r1.data(), d1.data(), 32);
        check(d0[0] == 2.0f && d0[16] == -2.0f, "MXFP4 expert 0 decoded values");
        check(d1[0] == 6.0f && d1[16] == -8.0f, "MXFP4 expert 1 decoded values");
    }
    std::fprintf(stderr, "ds41 test: GGUF core (64-bit, type-43, MXFP4, multi-shard expert slice) OK\n");
}

void test_tokenizer_deepseek3(const std::string & dir) {
    auto byte_to_utf8 = [](uint8_t b) -> std::string {
        uint32_t cp = 0;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) {
            cp = b;
        } else {
            uint32_t n = 0;
            for (uint32_t i = 0; i < b; ++i)
                if (!((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174)) ++n;
            cp = 256 + n;
        }
        std::string s;
        if (cp < 0x80) s.push_back(char(cp));
        else { s.push_back(char(0xC0 | (cp >> 6))); s.push_back(char(0x80 | (cp & 0x3F))); }
        return s;
    };
    auto write_tok = [&](const std::string & path, const std::string & pre) {
        GgufBuilder b;
        b.kv_str("tokenizer.ggml.model", "gpt2");
        b.kv_str("tokenizer.ggml.pre", pre);
        b.kv_u32("tokenizer.ggml.eos_token_id", 1);
        std::vector<std::string> toks = {"<bos>", "<eos>"};
        std::vector<int32_t> types = {3, 3};
        for (int i = 0; i < 256; ++i) { toks.push_back(byte_to_utf8(uint8_t(i))); types.push_back(1); }
        // Add merges: "12", "123", "1234", ".p", ".py", ZWJ+"a", Katakana U+30A2+U+30FB (must NOT merge across pass 3),
        // U+110BD (Cf format char, UTF-8 F0 91 82 BD): " "+F0 must NOT fire on " \U000110BDa", while "\U000110BDa" MUST merge;
        // " "+" " (must NOT merge on "  \x1C"), and " "+E2 (MUST merge on " \u2FFCa" because U+2FFC is Unicode 15.1 So).
        const std::string z0 = byte_to_utf8(0xE2), z1 = byte_to_utf8(0x80), z2 = byte_to_utf8(0x8D);
        const std::string ka0 = byte_to_utf8(0xE3), ka1 = byte_to_utf8(0x82), ka2 = byte_to_utf8(0xA2);  // U+30A2
        const std::string kd0 = byte_to_utf8(0xE3), kd1 = byte_to_utf8(0x83), kd2 = byte_to_utf8(0xBB);  // U+30FB
        const std::string ka = ka0 + ka1 + ka2, kd = kd0 + kd1 + kd2;
        const std::string sp = byte_to_utf8(' ');
        const std::string f0 = byte_to_utf8(0xF0), f1 = byte_to_utf8(0x91), f2 = byte_to_utf8(0x82), f3 = byte_to_utf8(0xBD);
        const std::string kns = f0 + f1 + f2 + f3;
        toks.insert(toks.end(), {"12", "123", "1234", ".p", ".py",
                                 z0 + z1, z0 + z1 + z2, z0 + z1 + z2 + "a",
                                 ka0 + ka1, ka, kd0 + kd1, kd, ka + kd,
                                 sp + f0, f0 + f1, f0 + f1 + f2, kns, kns + "a",
                                 sp + sp, sp + z0});
        types.insert(types.end(), 20, 1);
        b.kv_strs("tokenizer.ggml.tokens", toks);
        b.kv_arr<int32_t>("tokenizer.ggml.token_type", 5, types);
        b.kv_strs("tokenizer.ggml.merges",
                  {"1 2", "12 3", "123 4", ". p", ".p y",
                   z0 + " " + z1, (z0 + z1) + " " + z2, (z0 + z1 + z2) + " a",
                   ka0 + " " + ka1, (ka0 + ka1) + " " + ka2,
                   kd0 + " " + kd1, (kd0 + kd1) + " " + kd2,
                   ka + " " + kd,
                   sp + " " + f0, f0 + " " + f1, (f0 + f1) + " " + f2, (f0 + f1 + f2) + " " + f3, kns + " a",
                   sp + " " + sp, sp + " " + z0});
        b.write(path);
    };

    const std::string p_ds = dir + "/tok_joyai.gguf";
    const std::string p_q2 = dir + "/tok_qwen2.gguf";
    write_tok(p_ds, "joyai-llm");
    write_tok(p_q2, "qwen2");

    Tokenizer tok;
    tok.load(p_ds);
    const auto d_ids = tok.encode("12345");
    check(d_ids.size() == 3 && d_ids[0] == 259u && tok.decode(d_ids) == "12345", "joyai-llm splits 12345 as 123 + 45");
    const auto p_ids = tok.encode(".py");
    check(p_ids.size() == 1 && p_ids[0] == 262u, "joyai-llm keeps .py as one pre-token");
    // U+200D ZWJ (\xE2\x80\x8D) before 'a' is format (Cf), NOT \p{P}/\p{S}, so it attaches as optional prefix to 'a'.
    const auto z_ids = tok.encode("\xE2\x80\x8D""a");
    check(z_ids.size() == 1 && z_ids[0] == 265u, "joyai-llm does not misclassify U+200D ZWJ as punctuation");
    // Katakana middle dot U+30FB inside U+30A0..U+30FF splits from U+30A2 in pass 3 (matches HF tokenizer.json).
    const auto k_ids = tok.encode("\xE3\x82\xA2\xE3\x83\xBB");
    check(k_ids.size() == 2 && k_ids[0] == 267u && k_ids[1] == 269u, "joyai-llm splits Katakana U+30FB from U+30A2 in pass 3");
    // U+110BD (Kaithi number sign, Cf) is NOT \p{P}/\p{S}: " \U000110BDa" splits as [" ", "\U000110BDa"] (matches HF tokenizer.json).
    const auto cf_ids = tok.encode(" \xF0\x91\x82\xBD" "a");
    check(cf_ids.size() == 2 && cf_ids[0] == uint32_t(2 + ' ') && cf_ids[1] == 275u,
          "joyai-llm does not misclassify U+110BD (Cf) as punctuation");
    // U+001C (FS) is NOT Unicode White_Space: "  \x1C" splits as [" ", " ", "\x1C"] (must NOT merge spaces!).
    const auto fs_ids = tok.encode("  \x1C");
    check(fs_ids.size() == 3 && fs_ids[0] == uint32_t(2 + ' ') && fs_ids[1] == uint32_t(2 + ' ') && fs_ids[2] == uint32_t(2 + 0x1C),
          "joyai-llm treats U+001C as non-whitespace");
    // U+2FFC (Unicode 15.1 So) IS \p{S}: " \u2FFCa" merges leading space with U+2FFC and splits off 'a'.
    const auto idc_ids = tok.encode(" \xE2\xBF\xBC" "a");
    check(idc_ids.size() == 4 && idc_ids[0] == 277u && idc_ids[3] == uint32_t(2 + 'a'),
          "joyai-llm classifies U+2FFC as Unicode symbol");

    // Reloading a qwen2 GGUF resets deepseek3_ mode (qwen2 splits every single digit, so "12345" -> 5 tokens).
    tok.load(p_q2);
    const auto q_ids = tok.encode("12345");
    check(q_ids.size() == 5, "reloading non-deepseek tokenizer resets deepseek3_ mode");
    std::fprintf(stderr, "ds41 test: joyai-llm / deepseek3 tokenizer OK\n");
}

// Analytical 1-layer K=1, swiglu_clamp=0 independent oracle test (zero Engram, ratio=0).
void test_analytical_k1_unclamped(const std::string & dir) {
    constexpr int H = 4, V = 4, nh = 1, D = 4, rd = 2, qr = 4, og = 1, orank = 4, hc = 2, F = 4;
    GgufBuilder b;
    b.kv_str("general.architecture", "deepseek41");
    b.kv_u32("deepseek41.block_count", 1);
    b.kv_u32("deepseek41.embedding_length", H);
    b.kv_u32("deepseek41.attention.head_count", nh);
    b.kv_u32("deepseek41.attention.head_count_kv", 1);
    b.kv_u32("deepseek41.attention.key_length", D);
    b.kv_u32("deepseek41.attention.value_length", D);
    b.kv_u32("deepseek41.rope.dimension_count", rd);
    b.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kv_u32("deepseek41.attention.q_lora_rank", qr);
    b.kv_u32("deepseek41.attention.sliding_window", 4);
    b.kv_u32("deepseek41.attention.output_group_count", og);
    b.kv_u32("deepseek41.attention.output_lora_rank", orank);
    b.kv_u32("deepseek41.hyper_connection.count", hc);
    b.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 1);
    b.kv_f32("deepseek41.hyper_connection.epsilon", 0.0f);
    b.kv_u32("deepseek41.attention.indexer.head_count", 1);
    b.kv_u32("deepseek41.attention.indexer.key_length", 4);
    b.kv_u32("deepseek41.attention.indexer.top_k", 1);
    b.kv_arr<int32_t>("deepseek41.attention.compress_ratios", 5, {0});
    b.kv_arr<int32_t>("deepseek41.attention.kv_source_layers", 5, {});
    b.kv_arr<int32_t>("deepseek41.attention.indexer.source_layers", 5, {});
    b.kv_u32("deepseek41.expert_count", 2);
    b.kv_u32("deepseek41.expert_used_count", 1);  // K=1: must NOT cancel expert gate score!
    b.kv_u32("deepseek41.expert_shared_count", 0);
    b.kv_u32("deepseek41.expert_feed_forward_length", F);
    b.kv_u32("deepseek41.expert_gating_func", 4);
    b.kv_f32("deepseek41.expert_weights_scale", 1.0f);
    b.kv_bool("deepseek41.expert_weights_norm", true);
    b.kv_arr<float>("deepseek41.swiglu_clamp_exp", 6, {0.0f});  // limit=0: unclamped SwiGLU (must NOT zero!)

    // Token 0 embedding = [1, 1, 1, 1]; all attention outputs 0 -> residual stream stays [1,1,1,1] after attn.
    // Expert 0 gate/up/down = Identity, router logit for expert 0 = 4.0 -> score = sqrt(softplus(4.0)).
    // Output head = Identity -> logits = [1 + ffn_out, ...] where ffn_out > 0 (nonzero proves clamp=0 and K=1 work!).
    auto eye = [](int n) {
        std::vector<float> m(size_t(n) * size_t(n), 0.0f);
        for (int i = 0; i < n; ++i) m[size_t(i) * size_t(n) + size_t(i)] = 1.0f;
        return m;
    };
    std::vector<float> emb(H * V, 0.0f);
    for (int i = 0; i < H; ++i) emb[size_t(i)] = 1.0f;  // token 0 = [1,1,1,1]
    b.add_f32("token_embd.weight", {H, V}, emb);
    b.add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    b.add_f32("output.weight", {H, V}, eye(H));

    const std::string p = "blk.0.";
    b.add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
    b.add_f32(p + "attn_sinks.weight", {nh}, {0.0f});
    b.add_f32(p + "attn_q_a.weight", {H, qr}, std::vector<float>(H * qr, 0.0f));
    b.add_f32(p + "attn_q_a_norm.weight", {qr}, std::vector<float>(qr, 1.0f));
    b.add_f32(p + "attn_q_b.weight", {qr, nh * D}, std::vector<float>(qr * nh * D, 0.0f));
    b.add_f32(p + "attn_kv.weight", {H, D}, std::vector<float>(H * D, 0.0f));
    b.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, 1.0f));
    b.add_f32(p + "attn_output_a.weight", {nh * D / og, orank, og}, std::vector<float>(nh * D * orank, 0.0f));
    b.add_f32(p + "attn_output_b.weight", {og * orank, H}, std::vector<float>(og * orank * H, 0.0f));
    const int hc_dim = hc * H, hc_mix = (2 + hc) * hc;
    // base: pre=0 -> sigmoid(0)=0.5; post=0 -> 2*sigmoid(0)=1.0; comb=0 -> uniform 0.5
    b.add_f32(p + "hc_attn_fn.weight", {uint64_t(hc_dim), uint64_t(hc_mix)}, std::vector<float>(hc_dim * hc_mix, 0.0f));
    b.add_f32(p + "hc_attn_base.weight", {uint64_t(hc_mix)}, std::vector<float>(hc_mix, 0.0f));
    b.add_f32(p + "hc_attn_scale.weight", {3}, {0.0f, 0.0f, 0.0f});
    b.add_f32(p + "hc_ffn_fn.weight", {uint64_t(hc_dim), uint64_t(hc_mix)}, std::vector<float>(hc_dim * hc_mix, 0.0f));
    b.add_f32(p + "hc_ffn_base.weight", {uint64_t(hc_mix)}, std::vector<float>(hc_mix, 0.0f));
    b.add_f32(p + "hc_ffn_scale.weight", {3}, {0.0f, 0.0f, 0.0f});

    b.add_f32(p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
    // Router: expert 0 gets logit 4.0 (dot([1,1,1,1],[1,1,1,1])), expert 1 gets 0.0
    std::vector<float> gw = {1.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f};
    b.add_f32(p + "ffn_gate_inp.weight", {H, 2}, gw);
    b.add_f32(p + "exp_probs_b.bias", {2}, {0.f, 0.f});
    std::vector<float> exps_eye = eye(H);
    exps_eye.insert(exps_eye.end(), size_t(H * F), 0.0f);  // expert 0 = I, expert 1 = 0
    b.add_f32(p + "ffn_gate_exps.weight", {H, F, 2}, exps_eye);
    b.add_f32(p + "ffn_up_exps.weight", {H, F, 2}, exps_eye);
    // Non-uniform down weight: expert 0 row 0 col 0 = 2.0 -> adds 2 * score * silu(1) to coord 0 ONLY,
    // so final RMSNorm does not cancel the expert contribution!
    std::vector<float> down_exps(size_t(H * F * 2), 0.0f);
    down_exps[0] = 2.0f;
    b.add_f32(p + "ffn_down_exps.weight", {F, H, 2}, down_exps);

    const std::string path = dir + "/analytical_k1.gguf";
    b.write(path);

    const GgufFile g = gguf_open(path);
    // Reference act-quant MUST reject D=4 (not a multiple of 32) instead of silently skipping rounding!
    check_throws([&]() { Ds41CpuRef bad(g, Ds41ActQuant::Reference); }, "Reference act-quant rejects non-multiple-of-32 width");

    Ds41CpuRef ref(g, Ds41ActQuant::None);
    const auto logits = ref.step(0);
    const float expected_score = std::sqrt(std::log1p(std::exp(4.0f)));
    const float expected_silu1 = 1.0f / (1.0f + std::exp(-1.0f));
    const float c0 = 1.0f + 2.0f * expected_score * expected_silu1;
    const float rms_val = std::sqrt((c0 * c0 + 3.0f) / 4.0f + 1e-6f);
    const float exp_logit0 = c0 / rms_val;
    const float exp_logit1 = 1.0f / rms_val;
    check(std::fabs(logits[0] - exp_logit0) < 1e-4f, "analytical K=1 unclamped logit[0] matches exact closed form");
    check(std::fabs(logits[1] - exp_logit1) < 1e-4f, "analytical K=1 unclamped logit[1] matches exact closed form");
    std::fprintf(stderr, "ds41 test: analytical K=1 + unclamped SwiGLU oracle OK (got %.5f vs %.5f)\n", logits[0], exp_logit0);
}

// Analytical tests for:
//   - MoE sum + 1e-20 normalization under tiny logits (-30, -30)
//   - Ds41RowReader virtual t.gather callback
//   - Engram BF16 rounding obeying Ds41ActQuant::None vs Reference
//   - Independent FP8 (window KV + output) and FP4 (compressed KV midpoint 0.29296875/0.234375=1.25 + indexer E8M0)
//   - Candidate block underfill preserving causally visible compressed rows
void test_exact_numerics_and_rounding(const std::string & dir) {
    // 1. MoE sum + 1e-20 vs plain sum and vs default 6.1e-5 floor
    {
        MoeConfig mc;
        mc.n_expert = 2; mc.n_expert_used = 2; mc.gating = MoeGating::SqrtSoftplus;
        mc.norm_weights = true; mc.weight_scale = 1.0f; mc.weight_sum_add_eps = 1e-20f;
        const float logits30[2] = {-30.0f, -30.0f};
        const MoeSelection ds41_30 = moe_route(mc, logits30, nullptr);
        check(std::fabs(ds41_30.weights[0] - 0.5f) < 1e-5f, "MoE sum + 1e-20 avoids 6.1e-5 floor at (-30, -30)");
        // At (-86, -86), sqrt(softplus(-86)) ~= 2.115e-19, so sum + 1e-20 gives ~0.488453 (distinct from plain sum -> 0.5)!
        const float logits86[2] = {-86.0f, -86.0f};
        const MoeSelection ds41_86 = moe_route(mc, logits86, nullptr);
        const float s86 = std::sqrt(moe_softplus(-86.0f));
        const float exp86 = s86 / (2.0f * s86 + 1e-20f);
        check(std::fabs(ds41_86.weights[0] - exp86) < 1e-4f && ds41_86.weights[0] < 0.495f,
              "MoE sum + 1e-20 adds 1e-20 to denominator at (-86, -86)");
        mc.weight_sum_add_eps = 0.0f;
        const MoeSelection ggml = moe_route(mc, logits30, nullptr);
        check(ggml.weights[0] < 0.01f, "MoE default WEIGHT_SUM_EPS floor preserved");
    }

    // 2. Ds41RowReader dispatches virtual t.gather without calling g.read(t)
    {
        GgufFile g;
        GgufTensor t;
        t.type = GGML_F32;
        t.ne = {4, 3};
        t.gather = [](const std::vector<uint64_t> & rows, float * dst) {
            for (size_t i = 0; i < rows.size(); ++i) {
                for (int c = 0; c < 4; ++c) dst[i * 4 + size_t(c)] = float(rows[i]) + 0.3254547119140625f;
            }
        };
        g.tensors.emplace("virt.weight", std::move(t));
        Ds41RowReader rr;
        rr.open(g, "virt.weight");
        const int64_t req[2] = {-1, 0};
        std::vector<float> out_f32(8), out_bf16(8);
        rr.gather_f32(req, 2, out_f32.data(), false);
        rr.gather_f32(req, 2, out_bf16.data(), true);
        check(out_f32[0] == 0.0f && out_f32[4] == 0.3254547119140625f, "Ds41RowReader virtual gather preserves FP32");
        check(out_bf16[0] == 0.0f && out_bf16[4] == 0.326171875f, "Ds41RowReader virtual gather applies BF16 rounding");
    }

    // Shared 32-wide 1-layer builder helper (BF16-exact embeddings = [1..1], zero MoE, identity hc_pre/hc_post).
    constexpr int H = 32, V = 4, nh = 1, D = 32, rd = 2, qr = 32, og = 1, orank = 32, hc = 2, idx_h = 1, idx_d = 32, F = 32;
    auto eye = [](int n) {
        std::vector<float> m(size_t(n) * size_t(n), 0.0f);
        for (int i = 0; i < n; ++i) m[size_t(i) * size_t(n) + size_t(i)] = 1.0f;
        return m;
    };
    auto make_base = [&](int L, const std::vector<int32_t> & ratios, const std::vector<int32_t> & kv_src,
                         const std::vector<int32_t> & idx_src, int top_k, int cand_src, int cand_blk_k, int cand_bs,
                         bool with_engram) {
        GgufBuilder b;
        b.kv_str("general.architecture", "deepseek41");
        b.kv_u32("deepseek41.block_count", uint32_t(L));
        b.kv_u32("deepseek41.embedding_length", H);
        b.kv_u32("deepseek41.attention.head_count", nh);
        b.kv_u32("deepseek41.attention.head_count_kv", 1);
        b.kv_u32("deepseek41.attention.key_length", D);
        b.kv_u32("deepseek41.attention.value_length", D);
        b.kv_u32("deepseek41.rope.dimension_count", rd);
        b.kv_f32("deepseek41.rope.freq_base", 1e9f);
        b.kv_f32("deepseek41.attention.compress_rope_freq_base", 1e9f);
        b.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
        b.kv_u32("deepseek41.attention.q_lora_rank", qr);
        b.kv_u32("deepseek41.attention.sliding_window", 8);
        b.kv_u32("deepseek41.attention.output_group_count", og);
        b.kv_u32("deepseek41.attention.output_lora_rank", orank);
        b.kv_u32("deepseek41.hyper_connection.count", hc);
        b.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 1);
        b.kv_f32("deepseek41.hyper_connection.epsilon", 0.0f);
        b.kv_u32("deepseek41.attention.indexer.head_count", idx_h);
        b.kv_u32("deepseek41.attention.indexer.key_length", idx_d);
        b.kv_u32("deepseek41.attention.indexer.top_k", uint32_t(top_k));
        b.kv_arr<int32_t>("deepseek41.attention.compress_ratios", 5, ratios);
        b.kv_arr<int32_t>("deepseek41.attention.kv_source_layers", 5, kv_src);
        b.kv_arr<int32_t>("deepseek41.attention.indexer.source_layers", 5, idx_src);
        if (cand_src >= 0) {
            b.kv_i32("deepseek41.attention.indexer.candidate_source_layer", cand_src);
            b.kv_u32("deepseek41.attention.indexer.candidate_top_k_blocks", uint32_t(cand_blk_k));
            b.kv_u32("deepseek41.attention.indexer.candidate_block_size", uint32_t(cand_bs));
        }
        b.kv_u32("deepseek41.expert_count", 2);
        b.kv_u32("deepseek41.expert_used_count", 1);
        b.kv_u32("deepseek41.expert_shared_count", 0);
        b.kv_u32("deepseek41.expert_feed_forward_length", F);
        b.kv_u32("deepseek41.expert_gating_func", 4);
        b.kv_f32("deepseek41.expert_weights_scale", 1.0f);
        b.kv_bool("deepseek41.expert_weights_norm", true);
        if (with_engram) {
            b.kv_arr<int32_t>("deepseek41.ple.layers", 5, {0});
            b.kv_u32("deepseek41.ple.ngram_size", 2);
            b.kv_u32("deepseek41.ple.heads_per_ngram", 1);
            b.kv_u32("deepseek41.embedding_length_per_layer_input", 32);
            b.kv_u32("deepseek41.engram.pad_token_id", 2);
            b.kv_arr<int32_t>("deepseek41.engram.token_map", 5, {0, 1, 2, 3});
            b.kv_arr<uint64_t>("deepseek41.ple.layer_multipliers", 10, {1ull, 3ull});
            b.kv_arr<uint64_t>("deepseek41.ple.head_offsets", 10, {0ull});
            b.kv_arr<uint64_t>("deepseek41.ple.head_vocab_sizes", 10, {5ull});
        }
        return b;
    };
    auto add_zero_ffn_hc = [&](GgufBuilder & b, int l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t hc_dim = hc * H, hc_mix = (2 + hc) * hc;
        b.add_f32(p + "hc_attn_fn.weight", {hc_dim, hc_mix}, std::vector<float>(hc_dim * hc_mix, 0.0f));
        b.add_f32(p + "hc_attn_base.weight", {hc_mix}, std::vector<float>(hc_mix, 0.0f));
        b.add_f32(p + "hc_attn_scale.weight", {3}, {0.0f, 0.0f, 0.0f});
        b.add_f32(p + "hc_ffn_fn.weight", {hc_dim, hc_mix}, std::vector<float>(hc_dim * hc_mix, 0.0f));
        b.add_f32(p + "hc_ffn_base.weight", {hc_mix}, std::vector<float>(hc_mix, 0.0f));
        b.add_f32(p + "hc_ffn_scale.weight", {3}, {0.0f, 0.0f, 0.0f});
        b.add_f32(p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        b.add_f32(p + "ffn_gate_inp.weight", {H, 2}, std::vector<float>(H * 2, 0.0f));
        b.add_f32(p + "exp_probs_b.bias", {2}, {0.0f, 0.0f});
        b.add_f32(p + "ffn_gate_exps.weight", {H, F, 2}, std::vector<float>(H * F * 2, 0.0f));
        b.add_f32(p + "ffn_up_exps.weight", {H, F, 2}, std::vector<float>(H * F * 2, 0.0f));
        b.add_f32(p + "ffn_down_exps.weight", {F, H, 2}, std::vector<float>(F * H * 2, 0.0f));
    };
    auto add_select_head = [&](GgufBuilder & b, int c0, int c1, int c2, int c3) {
        std::vector<float> out_w(H * V, 0.0f);
        out_w[0 * H + c0] = 1.0f; out_w[1 * H + c1] = 1.0f; out_w[2 * H + c2] = 1.0f; out_w[3 * H + c3] = 1.0f;
        b.add_f32("output.weight", {H, V}, out_w);
    };

    // 3. Engram BF16 rounding obeys --act-quant fp32 vs ref (0.3254547119 vs 0.326171875)
    {
        auto b = make_base(1, {0}, {}, {}, 1, -1, 0, 0, true);
        std::vector<float> emb(H * V, 1.0f);  // BF16-exact!
        b.add_f32("token_embd.weight", {H, V}, emb);
        b.add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_select_head(b, 0, 1, 2, 31);

        std::vector<float> etbl(5 * 32, 0.0f);
        for (int r = 0; r < 5; ++r) etbl[size_t(r) * 32] = 0.3254547119140625f;
        b.add_f32("per_layer_token_embd.weight", {32, 5}, etbl);

        const std::string p = "blk.0.";
        b.add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        b.add_f32(p + "attn_sinks.weight", {nh}, {0.0f});
        b.add_f32(p + "attn_q_a.weight", {H, qr}, std::vector<float>(H * qr, 0.0f));
        b.add_f32(p + "attn_q_a_norm.weight", {qr}, std::vector<float>(qr, 1.0f));
        b.add_f32(p + "attn_q_b.weight", {qr, nh * D}, std::vector<float>(qr * nh * D, 0.0f));
        b.add_f32(p + "attn_kv.weight", {H, D}, std::vector<float>(H * D, 0.0f));
        b.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, 1.0f));
        b.add_f32(p + "attn_output_a.weight", {D, orank, og}, std::vector<float>(D * orank, 0.0f));
        b.add_f32(p + "attn_output_b.weight", {orank, H}, std::vector<float>(orank * H, 0.0f));
        // engram_kv: key streams 0,1 = [e0..e0], val = [e0, 0..0]
        std::vector<float> ekv(32 * (hc + 1) * H, 0.0f);
        for (int row = 0; row < hc * H; ++row) ekv[size_t(row) * 32 + 0] = 1.0f;
        ekv[size_t(hc * H) * 32 + 0] = 1.0f;
        b.add_f32(p + "engram_kv.weight", {32, (hc + 1) * H}, ekv);
        b.add_f32(p + "engram_gate.weight", {H, hc}, std::vector<float>(H * hc, 1.0f));
        add_zero_ffn_hc(b, 0);

        const std::string path = dir + "/exact_engram_bf16.gguf";
        b.write(path);
        const GgufFile g = gguf_open(path);
        const float gate = moe_sigmoid(std::sqrt(std::sqrt(float(H))));
        Ds41CpuRef r_fp32(g, Ds41ActQuant::None);
        Ds41CpuRef r_ref(g, Ds41ActQuant::Reference);
        const auto l_fp32 = r_fp32.step(0);
        const auto l_ref = r_ref.step(0);
        const float got_fp32 = (l_fp32[0] / l_fp32[3] - 1.0f) / gate;
        const float got_ref = (l_ref[0] / l_ref[3] - 1.0f) / gate;
        check(std::fabs(got_fp32 - 0.3254547119140625f) < 1e-5f, "--act-quant fp32 preserves non-BF16 Engram value");
        check(std::fabs(got_ref - 0.326171875f) < 1e-5f, "--act-quant ref rounds Engram value to BF16");
    }

    // 4. Compressed KV FP4 E4M3 midpoint (0.29296875 / 0.234375 = 1.25 -> 0.234375, NOT 0.3515625) + Output FP8 rounding
    {
        auto b = make_base(1, {1}, {0}, {0}, 1, -1, 0, 0, false);
        b.add_f32("token_embd.weight", {H, V}, std::vector<float>(H * V, 1.0f));
        b.add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_select_head(b, 0, 1, 2, 31);

        const std::string p = "blk.0.";
        b.add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        b.add_f32(p + "attn_sinks.weight", {nh}, {-100.0f});
        b.add_f32(p + "attn_q_a.weight", {H, qr}, std::vector<float>(H * qr, 0.0f));
        b.add_f32(p + "attn_q_a_norm.weight", {qr}, std::vector<float>(qr, 1.0f));
        b.add_f32(p + "attn_q_b.weight", {qr, nh * D}, std::vector<float>(qr * nh * D, 0.0f));
        b.add_f32(p + "attn_kv.weight", {H, D}, std::vector<float>(H * D, 0.0f));
        b.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, 1.0f));
        b.add_f32(p + "attn_output_a.weight", {D, orank, og}, eye(D));
        b.add_f32(p + "attn_output_b.weight", {orank, H}, eye(H));

        // Compressor latent = [1.40625, 0.29296875, 0..0], compensated RMSNorm so pre-FP4 ckv == latent exactly!
        std::vector<float> ckv_w(D * H, 0.0f);
        for (int k = 0; k < H; ++k) {
            ckv_w[0 * H + k] = 1.40625f / float(H);
            ckv_w[1 * H + k] = 0.29296875f / float(H);
        }
        const float rms_ckv = std::sqrt((1.40625f * 1.40625f + 0.29296875f * 0.29296875f) / float(D) + 1e-20f);
        b.add_f32(p + "attn_compressor_kv.weight", {H, D}, ckv_w);
        b.add_f32(p + "attn_compressor_norm.weight", {D}, std::vector<float>(D, rms_ckv));
        b.add_f32(p + "indexer.attn_k.weight", {D, idx_d}, std::vector<float>(D * idx_d, 0.0f));
        b.add_f32(p + "indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
        b.add_f32(p + "indexer.attn_q_b.weight", {qr, idx_h * idx_d}, std::vector<float>(qr * idx_h * idx_d, 0.0f));
        b.add_f32(p + "indexer.proj.weight", {H, idx_h}, std::vector<float>(H * idx_h, 0.0f));
        add_zero_ffn_hc(b, 0);

        const std::string path = dir + "/exact_fp4_midpoint.gguf";
        b.write(path);
        const GgufFile g = gguf_open(path);
        Ds41CpuRef r_fp32(g, Ds41ActQuant::None);
        Ds41CpuRef r_ref(g, Ds41ActQuant::Reference);
        const auto l_fp32 = r_fp32.step(0);
        const auto l_ref = r_ref.step(0);
        const float o0_fp32 = l_fp32[0] / l_fp32[3] - 1.0f, o1_fp32 = l_fp32[1] / l_fp32[3] - 1.0f;
        const float o0_ref = l_ref[0] / l_ref[3] - 1.0f, o1_ref = l_ref[1] / l_ref[3] - 1.0f;
        // FP32: o = 0.5 * [1.40625, 0.29296875] = [0.703125, 0.146484375]
        check(std::fabs(o0_fp32 - 0.703125f) < 1e-5f && std::fabs(o1_fp32 - 0.146484375f) < 1e-5f,
              "FP32 compressed KV exact unrounded output");
        // Ref: ckv rounds via E4M3 scale 0.234375 -> [1.40625, 0.234375]; o = [0.703125, 0.1171875] -> FP8 [0.6875, 0.1171875]
        // (Reciprocal bug * inv_s would give o1 = 0.171875!)
        check(std::fabs(o0_ref - 0.6875f) < 1e-5f, "Ref output FP8 rounds 0.703125 -> 0.6875");
        check(std::fabs(o1_ref - 0.1171875f) < 1e-5f, "Ref FP4 midpoint 0.29296875/0.234375=1.25 rounds to even (0.234375)");
    }

    // 5. Independent window KV FP8 rounding check (affecting Q*K score before softmax, independent of O rounding)
    {
        auto b = make_base(1, {0}, {}, {}, 1, -1, 0, 0, false);
        b.add_f32("token_embd.weight", {H, V}, std::vector<float>(H * V, 1.0f));
        b.add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_select_head(b, 0, 1, 2, 31);

        const std::string p = "blk.0.";
        b.add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        b.add_f32(p + "attn_sinks.weight", {nh}, {7.0f});
        // Q = [0, 40.0, 0..0] via qr = [1..1], q_b row 1 = [40/32..]
        std::vector<float> qa(qr * H, 1.0f / float(H));
        std::vector<float> qb(D * qr, 0.0f);
        for (int k = 0; k < qr; ++k) qb[1 * qr + k] = 40.0f / float(qr);
        b.add_f32(p + "attn_q_a.weight", {H, qr}, qa);
        b.add_f32(p + "attn_q_a_norm.weight", {qr}, std::vector<float>(qr, 1.0f));
        b.add_f32(p + "attn_q_b.weight", {qr, nh * D}, qb);
        // Window KV before FP8 = [1.0, 0.98, 0..0]; FP8 scale 2^-8 rounds 0.98 (250.88) -> 1.0 (256), well above midpoint 248!
        std::vector<float> kvw(D * H, 0.0f);
        for (int k = 0; k < H; ++k) { kvw[0 * H + k] = 1.0f / float(H); kvw[1 * H + k] = 0.98f / float(H); }
        const float rms_kv = std::sqrt((1.0f + 0.98f * 0.98f) / float(D) + 1e-20f);
        b.add_f32(p + "attn_kv.weight", {H, D}, kvw);
        b.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, rms_kv));
        b.add_f32(p + "attn_output_a.weight", {D, orank, og}, eye(D));
        b.add_f32(p + "attn_output_b.weight", {orank, H}, eye(H));
        add_zero_ffn_hc(b, 0);

        const std::string path = dir + "/exact_win_kv_fp8.gguf";
        b.write(path);
        const GgufFile g = gguf_open(path);
        Ds41CpuRef r_fp32(g, Ds41ActQuant::None);
        Ds41CpuRef r_ref(g, Ds41ActQuant::Reference);
        const auto l_fp32 = r_fp32.step(0);
        const auto l_ref = r_ref.step(0);
        const float o0_fp32 = l_fp32[0] / l_fp32[3] - 1.0f;
        const float o0_ref = l_ref[0] / l_ref[3] - 1.0f;
        const float exp_w_fp32 = 1.0f / (1.0f + std::exp(7.0f - 40.0f * 0.98f / std::sqrt(float(D))));
        // Ref: kv[1] -> 1.0 -> w = sigmoid(40/sqrt(32) - 7.0) = 0.51776 -> FP8(scale 2^-9): 265.1 -> 256*2^-9 = 0.5
        // (Without kv FP8 rounding, w = 0.4824 -> FP8 rounds to 240*2^-9 = 0.46875!)
        check(std::fabs(o0_fp32 - exp_w_fp32) < 1e-5f, "FP32 window KV attention score matches exact closed form");
        check(std::fabs(o0_ref - 0.5f) < 1e-5f, "Ref window KV FP8 rounds 0.98 -> 1.0 before Q*K softmax");
    }

    // 6. Independent indexer FP4 E8M0 rounding check: flips top-1 winner from token 0 (FP32) to token 1 (Ref)!
    {
        auto b = make_base(1, {1}, {0}, {0}, 1, -1, 0, 0, false);
        // Token 0 emb = [1, 0..0], Token 1 emb = [0, 1, 0..0] (both BF16-exact!)
        std::vector<float> emb(H * V, 0.0f);
        emb[0 * H + 0] = 1.0f; emb[1 * H + 1] = 1.0f;
        b.add_f32("token_embd.weight", {H, V}, emb);
        b.add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_select_head(b, 0, 1, 2, 3);

        const std::string p = "blk.0.";
        // attn_norm scales by 1/sqrt(32) so x_norm[tok0] = e0, x_norm[tok1] = e1!
        const float inv_sq = 1.0f / std::sqrt(float(H));
        b.add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, inv_sq));
        b.add_f32(p + "attn_sinks.weight", {nh}, {-100.0f});
        b.add_f32(p + "attn_q_a.weight", {H, qr}, eye(H));
        b.add_f32(p + "attn_q_a_norm.weight", {qr}, std::vector<float>(qr, inv_sq));
        b.add_f32(p + "attn_q_b.weight", {qr, nh * D}, std::vector<float>(qr * nh * D, 0.0f));
        b.add_f32(p + "attn_kv.weight", {H, D}, std::vector<float>(H * D, 0.0f));
        b.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, 1.0f));
        b.add_f32(p + "attn_output_a.weight", {D, orank, og}, eye(D));
        b.add_f32(p + "attn_output_b.weight", {orank, H}, eye(H));

        // ckv[0] = [0, 0, 1, 0..], ckv[1] = [0, 0, 0, 1, 0..] (coords 2 & 3 disjoint from emb coords 0 & 1!)
        std::vector<float> ckv_w(D * H, 0.0f);
        ckv_w[2 * H + 0] = 1.0f;
        ckv_w[3 * H + 1] = 1.0f;
        b.add_f32(p + "attn_compressor_kv.weight", {H, D}, ckv_w);
        b.add_f32(p + "attn_compressor_norm.weight", {D}, std::vector<float>(D, inv_sq));
        // Equal-norm ik vectors (slack norm in coord 2 where iq[2]=0) so a single k_norm preserves BOTH exact values:
        // ik[0] = [6.0, 1.24, c0, 0..], ik[1] = [5.9, 1.26, c1, 0..] (both sum_sq == 40.0, amax <= 6.0 -> s = 1.0).
        // With s = 1.0 (E8M0): FP4 rounds ik[0] -> [6.0, 1.0, ...], ik[1] -> [6.0, 1.5, ...].
        // iq = [6.0, 6.0, 0..]: FP32 prefers tok0 (43.44 > 42.96), FP4 prefers tok1 (45.0 > 42.0)!
        const float c0 = std::sqrt(40.0f - 6.0f * 6.0f - 1.24f * 1.24f);
        const float c1 = std::sqrt(40.0f - 5.9f * 5.9f - 1.26f * 1.26f);
        const float rms_ik = std::sqrt(40.0f / float(idx_d) + 1e-20f);
        std::vector<float> ik_w(idx_d * D, 0.0f);
        ik_w[0 * D + 2] = 6.0f; ik_w[1 * D + 2] = 1.24f; ik_w[2 * D + 2] = c0;
        ik_w[0 * D + 3] = 5.9f; ik_w[1 * D + 3] = 1.26f; ik_w[2 * D + 3] = c1;
        b.add_f32(p + "indexer.attn_k.weight", {D, idx_d}, ik_w);
        b.add_f32(p + "indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, rms_ik));
        std::vector<float> iq_w(idx_d * qr, 0.0f);
        iq_w[0 * qr + 1] = 6.0f; iq_w[1 * qr + 1] = 6.0f;  // token 1 query = [6.0, 6.0, 0..]
        b.add_f32(p + "indexer.attn_q_b.weight", {qr, idx_h * idx_d}, iq_w);
        b.add_f32(p + "indexer.proj.weight", {H, idx_h}, std::vector<float>(H * idx_h, 1.0f));
        add_zero_ffn_hc(b, 0);

        const std::string path = dir + "/exact_indexer_fp4.gguf";
        b.write(path);
        const GgufFile g = gguf_open(path);
        Ds41CpuRef r_fp32(g, Ds41ActQuant::None);
        Ds41CpuRef r_ref(g, Ds41ActQuant::Reference);
        const auto l_fp32 = r_fp32.forward_sequence({0, 1});
        const auto l_ref = r_ref.forward_sequence({0, 1});
        // At t=1: coord 2 comes from ckv[0], coord 3 comes from ckv[1].
        check(l_fp32[1 * V + 2] > l_fp32[1 * V + 3] + 0.1f, "FP32 indexer picks compressed row 0 (43.44 > 42.96)");
        check(l_ref[1 * V + 3] > l_ref[1 * V + 2] + 0.1f, "Ref FP4 E8M0 indexer flips top-1 to row 1 (45.0 > 42.0)");
    }

    // 7. Candidate underfill preserves all causally visible rows (T=3, top_k=3, cand_top_k_blocks=1, cand_bs=2)
    {
        auto b = make_base(2, {1, 1}, {0}, {0, 1}, /*top_k=*/3, /*cand_src=*/0, /*cand_blk_k=*/1, /*cand_bs=*/2, false);
        std::vector<float> emb(H * V, 0.0f);
        emb[0 * H + 0] = 1.0f; emb[1 * H + 1] = 1.0f; emb[2 * H + 2] = 1.0f;
        b.add_f32("token_embd.weight", {H, V}, emb);
        b.add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_select_head(b, 4, 5, 6, 31);

        const float inv_sq = 1.0f / std::sqrt(float(H));
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            b.add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, inv_sq));
            b.add_f32(p + "attn_sinks.weight", {nh}, {-100.0f});
            b.add_f32(p + "attn_q_a.weight", {H, qr}, std::vector<float>(H * qr, 0.0f));
            b.add_f32(p + "attn_q_a_norm.weight", {qr}, std::vector<float>(qr, 1.0f));
            b.add_f32(p + "attn_q_b.weight", {qr, nh * D}, std::vector<float>(qr * nh * D, 0.0f));
            b.add_f32(p + "attn_kv.weight", {H, D}, std::vector<float>(H * D, 0.0f));
            b.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, 1.0f));
            // Layer 0 writes 0 to residual (only populates ckv + cand_blk); layer 1 writes attention output via I.
            b.add_f32(p + "attn_output_a.weight", {D, orank, og}, l == 0 ? std::vector<float>(D * orank, 0.0f) : eye(D));
            b.add_f32(p + "attn_output_b.weight", {orank, H}, l == 0 ? std::vector<float>(orank * H, 0.0f) : eye(H));
            if (l == 0) {
                std::vector<float> ckv_w(D * H, 0.0f);
                ckv_w[4 * H + 0] = 1.0f; ckv_w[5 * H + 1] = 1.0f; ckv_w[6 * H + 2] = 1.0f;
                b.add_f32(p + "attn_compressor_kv.weight", {H, D}, ckv_w);
                b.add_f32(p + "attn_compressor_norm.weight", {D}, std::vector<float>(D, inv_sq));
                b.add_f32(p + "indexer.attn_k.weight", {D, idx_d}, std::vector<float>(D * idx_d, 0.0f));
                b.add_f32(p + "indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
            }
            b.add_f32(p + "indexer.attn_q_b.weight", {qr, idx_h * idx_d}, std::vector<float>(qr * idx_h * idx_d, 0.0f));
            b.add_f32(p + "indexer.proj.weight", {H, idx_h}, std::vector<float>(H * idx_h, 0.0f));
            add_zero_ffn_hc(b, l);
        }
        const std::string path = dir + "/exact_cand_underfill.gguf";
        b.write(path);
        const GgufFile g = gguf_open(path);
        Ds41CpuRef r(g, Ds41ActQuant::None);
        const auto logits = r.forward_sequence({0, 1, 2});
        // At t=2, all 3 causally visible compressed rows {0,1,2} must be attended equally (coords 4, 5, 6 equal and > 0).
        const float l4 = logits[2 * V + 0], l5 = logits[2 * V + 1], l6 = logits[2 * V + 2];
        check(l4 > 0.1f && std::fabs(l4 - l6) < 1e-5f && std::fabs(l5 - l6) < 1e-5f,
              "candidate underfill preserves causally visible compressed rows");
    }
    std::fprintf(stderr, "ds41 test: exact numerics (MoE 1e-20, virtual gather, Engram/FP8/FP4/candidate) OK\n");
}

// Build a 2-shard 6-layer DS4.1 fixture:
// - Shard 1: metadata + 0 tensors (matches real UD-IQ1_S layout!)
// - Shard 2: all tensors, with Engram table as Unsloth type-43 MXFP8_BLK and routed experts on layer 0 as MXFP4!
template<bool iq = false, bool mixed_float0 = false, bool dense_bf16 = false, bool iq_size_classes = false>
std::string write_2shard_ds41_fixture(const std::string & dir, uint64_t big_mult_over_2p53) {
    constexpr int L = 6, V = 24, nh = 4, D = 32, rd = 8, qr = 16, og = 2, orank = 8, hc = 4;
    constexpr int idx_h = 2, idx_d = 32, E = 4, K = 2, ngram = 4, e_heads = 2, e_hd = 32, e_cols = 6;
    constexpr int H = iq ? 256 : 32, F = iq_size_classes ? 512 : H;

    GgufBuilder s1, s2;
    s1.kv_str("general.architecture", "deepseek41");
    s1.kv_str("general.quantized_by", "Unsloth");
    s1.kv_u32("split.no", 0);
    s1.kv_u32("split.count", 2);
    s1.kv_u32("deepseek41.block_count", L);
    s1.kv_u32("deepseek41.embedding_length", H);
    s1.kv_u32("deepseek41.attention.head_count", nh);
    s1.kv_u32("deepseek41.attention.head_count_kv", 1);
    s1.kv_u32("deepseek41.attention.key_length", D);
    s1.kv_u32("deepseek41.attention.value_length", D);
    s1.kv_u32("deepseek41.rope.dimension_count", rd);
    s1.kv_f32("deepseek41.rope.freq_base", 10000.0f);
    s1.kv_f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    s1.kv_f32("deepseek41.rope.scaling.factor", 4.0f);
    s1.kv_u32("deepseek41.rope.scaling.original_context_length", 32);
    s1.kv_f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    s1.kv_f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);
    s1.kv_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    s1.kv_u32("deepseek41.attention.q_lora_rank", qr);
    s1.kv_u32("deepseek41.attention.sliding_window", 3);
    s1.kv_u32("deepseek41.attention.output_group_count", og);
    s1.kv_u32("deepseek41.attention.output_lora_rank", orank);
    s1.kv_u32("deepseek41.hyper_connection.count", hc);
    s1.kv_u32("deepseek41.hyper_connection.sinkhorn_iterations", 6);
    s1.kv_f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    s1.kv_u32("deepseek41.attention.indexer.head_count", idx_h);
    s1.kv_u32("deepseek41.attention.indexer.key_length", idx_d);
    s1.kv_u32("deepseek41.attention.indexer.top_k", 3);
    s1.kv_arr<int32_t>("deepseek41.attention.compress_ratios", 5, {0, 2, 2, 1, 1, 1});
    s1.kv_arr<int32_t>("deepseek41.attention.kv_source_layers", 5, {1, 3});
    s1.kv_arr<int32_t>("deepseek41.attention.indexer.source_layers", 5, {1, 3, 5});
    s1.kv_i32("deepseek41.attention.indexer.candidate_source_layer", 3);
    s1.kv_u32("deepseek41.attention.indexer.candidate_top_k_blocks", 2);
    s1.kv_u32("deepseek41.attention.indexer.candidate_block_size", 2);
    s1.kv_u32("deepseek41.expert_count", E);
    s1.kv_u32("deepseek41.expert_used_count", K);
    s1.kv_u32("deepseek41.expert_shared_count", 1);
    s1.kv_u32("deepseek41.expert_feed_forward_length", F);
    s1.kv_u32("deepseek41.expert_gating_func", 4);
    s1.kv_f32("deepseek41.expert_weights_scale", 1.5f);
    s1.kv_bool("deepseek41.expert_weights_norm", true);
    s1.kv_arr<float>("deepseek41.swiglu_clamp_exp", 6, std::vector<float>(L, 10.0f));
    s1.kv_arr<float>("deepseek41.swiglu_clamp_shexp", 6, std::vector<float>(L, 10.0f));

    // Engram on layers [1, 4], with a >2^53 multiplier to protect exact 64-bit metadata!
    s1.kv_arr<int32_t>("deepseek41.ple.layers", 5, {1, 4});
    s1.kv_u32("deepseek41.ple.ngram_size", ngram);
    s1.kv_u32("deepseek41.ple.heads_per_ngram", e_heads);
    s1.kv_u32("deepseek41.embedding_length_per_layer_input", e_hd);
    s1.kv_u32("deepseek41.engram.pad_token_id", 2);
    std::vector<int32_t> tmap(V);
    for (int i = 0; i < V; ++i) tmap[size_t(i)] = i % 11;
    s1.kv_arr<int32_t>("deepseek41.engram.token_map", 5, tmap);
    s1.kv_arr<uint64_t>("deepseek41.ple.layer_multipliers", 10,
                        {big_mult_over_2p53, 4839876093313ull, 35959672319349ull, 73987337458391ull,
                         67716810739261ull, 51510806800915ull, 30921347202721ull, 82619226485591ull});
    std::vector<uint64_t> offs, primes;
    uint64_t cur_off = 0;
    const uint64_t prime_pool[12] = {7, 11, 13, 17, 19, 23, 7, 11, 13, 17, 19, 23};
    for (int c = 0; c < 12; ++c) { offs.push_back(cur_off); primes.push_back(prime_pool[c]); cur_off += prime_pool[c]; }
    s1.kv_arr<uint64_t>("deepseek41.ple.head_offsets", 10, offs);
    s1.kv_arr<uint64_t>("deepseek41.ple.head_vocab_sizes", 10, primes);

    // Shard 2 holds all tensors (including Unsloth type-43 Engram table and MXFP4 experts on layer 0)
    s2.kv_u32("split.no", 1);
    s2.kv_u32("split.count", 2);
    s2.add_f32("token_embd.weight", {H, V}, det_weights(H * V, 10, 0.25f));
    s2.add_f32("output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    s2.add_f32("output.weight", {H, V}, det_weights(H * V, 11, 0.2f));

    // Engram table: cur_off = 180 rows * 32 elems = 5760 elems -> raw=5760 B, MXFP8=5940 B (unambiguously MXFP8 on shard 2!)
    std::vector<uint8_t> engram_raw(cur_off * 33);
    for (uint64_t r = 0; r < cur_off; ++r) {
        engram_raw[r * 33] = uint8_t(125 + (r % 3));
        for (int j = 0; j < 32; ++j) {
            const uint8_t sign = ((r + uint64_t(j)) & 1u) ? 0x80u : 0x00u;
            engram_raw[r * 33 + 1 + size_t(j)] = sign | uint8_t(0x28u + ((r * 7 + uint64_t(j)) & 0x0Fu));
        }
    }
    s2.add_raw("per_layer_token_embd.weight", GGML_F8_E4M3, {uint64_t(e_hd), cur_off}, engram_raw);

    uint32_t seed = 100;
    auto add_dense = [&](const std::string &name, std::vector<uint64_t> dims, const std::vector<float> &vals) {
        if constexpr (dense_bf16) {
            std::vector<uint8_t> bf16(vals.size() * sizeof(uint16_t));
            for (size_t j = 0; j < vals.size(); ++j) {
                uint32_t bits;
                std::memcpy(&bits, &vals[j], sizeof(bits));
                const uint16_t rounded = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
                std::memcpy(bf16.data() + j * sizeof(rounded), &rounded, sizeof(rounded));
            }
            s2.add_raw(name, GGML_BF16, std::move(dims), std::move(bf16));
        } else {
            s2.add_f32(name, std::move(dims), vals);
        }
    };
    for (int i = 0; i < L; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        s2.add_f32(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        s2.add_f32(p + "attn_sinks.weight", {nh}, det_weights(nh, ++seed, 0.3f));
        add_dense(p + "attn_q_a.weight", {H, qr}, det_weights(H * qr, ++seed));
        s2.add_f32(p + "attn_q_a_norm.weight", {qr}, std::vector<float>(qr, 1.0f));
        add_dense(p + "attn_q_b.weight", {qr, nh * D}, det_weights(qr * nh * D, ++seed));
        add_dense(p + "attn_kv.weight", {H, D}, det_weights(H * D, ++seed));
        s2.add_f32(p + "attn_kv_a_norm.weight", {D}, std::vector<float>(D, 1.0f));
        // Store attn_output_a as 2-D [nh*D/og, orank*og] on odd layers, 3-D on even layers!
        if (i & 1) add_dense(p + "attn_output_a.weight", {nh * D / og, orank * og}, det_weights(nh * D * orank, ++seed));
        else add_dense(p + "attn_output_a.weight", {nh * D / og, orank, og}, det_weights(nh * D * orank, ++seed));
        add_dense(p + "attn_output_b.weight", {og * orank, H}, det_weights(og * orank * H, ++seed));

        const uint64_t hc_dim = hc * H, hc_mix = (2 + hc) * hc;
        s2.add_f32(p + "hc_attn_fn.weight", {hc_dim, hc_mix}, det_weights(hc_dim * hc_mix, ++seed, 0.05f));
        s2.add_f32(p + "hc_attn_base.weight", {hc_mix}, det_weights(hc_mix, ++seed, 0.1f));
        s2.add_f32(p + "hc_attn_scale.weight", {3}, {0.1f, 0.1f, 0.1f});
        const auto fn = det_weights(hc_dim * hc_mix, ++seed, 0.05f);
        std::vector<uint8_t> bf16(fn.size() * sizeof(uint16_t));
        for (size_t j = 0; j < fn.size(); ++j) {
            uint32_t bits;
            std::memcpy(&bits, &fn[j], sizeof(bits));
            const uint16_t rounded = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
            std::memcpy(bf16.data() + j * sizeof(rounded), &rounded, sizeof(rounded));
        }
        s2.add_raw(p + "hc_ffn_fn.weight", GGML_BF16, {hc_dim, hc_mix}, std::move(bf16));
        s2.add_f32(p + "hc_ffn_base.weight", {hc_mix}, det_weights(hc_mix, ++seed, 0.1f));
        s2.add_f32(p + "hc_ffn_scale.weight", {3}, {0.1f, 0.1f, 0.1f});

        if (i == 1 || i == 3) {
            s2.add_f32(p + "attn_compressor_kv.weight", {H, D}, det_weights(H * D, ++seed));
            s2.add_f32(p + "attn_compressor_norm.weight", {D}, std::vector<float>(D, 1.0f));
            if (i == 1) s2.add_f32(p + "attn_compressor_gate.weight", {H, D}, det_weights(H * D, ++seed));
            s2.add_f32(p + "indexer.attn_k.weight", {D, idx_d}, det_weights(D * idx_d, ++seed));
            s2.add_f32(p + "indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
        }
        if (i == 1 || i == 3 || i == 5) {
            add_dense(p + "indexer.attn_q_b.weight", {qr, idx_h * idx_d}, det_weights(qr * idx_h * idx_d, ++seed));
            add_dense(p + "indexer.proj.weight", {H, idx_h}, det_weights(H * idx_h, ++seed));
        }
        if (i == 1 || i == 4) {
            add_dense(p + "engram_kv.weight", {uint64_t(e_cols * e_hd), H * (hc + 1)},
                      det_weights(size_t(e_cols * e_hd) * H * (hc + 1), ++seed, 0.06f));
            s2.add_f32(p + "engram_gate.weight", {H, hc}, det_weights(H * hc, ++seed, 0.5f));
        }

        s2.add_f32(p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        s2.add_f32(p + "ffn_gate_inp.weight", {H, E}, det_weights(H * E, ++seed, 0.2f));
        s2.add_f32(p + "exp_probs_b.bias", {E}, det_weights(E, ++seed, 0.05f));
        if constexpr (iq) {
            if constexpr (mixed_float0) {
                if (i == 0) {
                    auto make_mx_exps = [&](int cols, int rows) {
                        std::vector<uint8_t> raw;
                        for (int e = 0; e < E; ++e)
                            for (int r = 0; r < rows; ++r)
                                for (int blk_i = 0; blk_i < cols / 32; ++blk_i) {
                                    auto blk = make_mxfp4_block(uint8_t(124 + ((e + blk_i) & 1)),
                                                                uint8_t((e + r + blk_i) & 3), uint8_t(8 + ((e + r) & 3)));
                                    raw.insert(raw.end(), blk.begin(), blk.end());
                                }
                        return raw;
                    };
                    s2.add_raw(p + "ffn_gate_exps.weight", GGML_MXFP4, {H, F, E}, make_mx_exps(H, F));
                    s2.add_raw(p + "ffn_up_exps.weight", GGML_MXFP4, {H, F, E}, make_mx_exps(H, F));
                    s2.add_raw(p + "ffn_down_exps.weight", GGML_MXFP4, {F, H, E}, make_mx_exps(F, H));
                }
            }
            if (!mixed_float0 || i != 0) {
            const auto add_iq = [&](const char *name, bool iq1, int cols, int rows) {
                const int bytes = iq1 ? 50 : 66;
                const int blocks = rows * (cols / 256);
                std::vector<uint8_t> raw(size_t(blocks) * E * bytes);
                for (int r = 0; r < blocks * E; ++r) {
                    uint8_t *block = raw.data() + size_t(r) * bytes;
                    block[0] = 0;
                    block[1] = uint8_t(0x20 + (r / blocks));
                    for (int j = 2; j < bytes; ++j) block[j] = uint8_t(r * 13 + j * 7 + i * 19);
                }
                s2.add_raw(p + name, iq1 ? GGML_IQ1_S : GGML_IQ2_XXS, {uint64_t(cols), uint64_t(rows), E}, std::move(raw));
            };
            add_iq("ffn_gate_exps.weight", !iq_size_classes || i < 4, H, F);
            add_iq("ffn_up_exps.weight", !iq_size_classes || i < 4, H, F);
            add_iq("ffn_down_exps.weight", iq_size_classes && i < 2, F, H);
            }
        } else if (i == 0) {
            // Layer 0 uses MXFP4 routed experts (17 B per 32 weights) on shard 2!
            auto make_mx_exps = [&](uint8_t base_e) {
                std::vector<uint8_t> raw;
                for (int e = 0; e < E; ++e)
                    for (int r = 0; r < F; ++r) {
                        auto blk = make_mxfp4_block(uint8_t(base_e + (e & 1)), uint8_t((e + r) & 3), uint8_t(8 + ((e + r) & 3)));
                        raw.insert(raw.end(), blk.begin(), blk.end());
                    }
                return raw;
            };
            s2.add_raw(p + "ffn_gate_exps.weight", GGML_MXFP4, {H, F, E}, make_mx_exps(124));
            s2.add_raw(p + "ffn_up_exps.weight", GGML_MXFP4, {H, F, E}, make_mx_exps(124));
            s2.add_raw(p + "ffn_down_exps.weight", GGML_MXFP4, {F, H, E}, make_mx_exps(124));
        } else {
            s2.add_f32(p + "ffn_gate_exps.weight", {H, F, E}, det_weights(H * F * E, ++seed));
            s2.add_f32(p + "ffn_up_exps.weight", {H, F, E}, det_weights(H * F * E, ++seed));
            s2.add_f32(p + "ffn_down_exps.weight", {F, H, E}, det_weights(F * H * E, ++seed));
        }
        add_dense(p + "ffn_gate_shexp.weight", {H, F}, det_weights(H * F, ++seed));
        add_dense(p + "ffn_up_shexp.weight", {H, F}, det_weights(H * F, ++seed));
        add_dense(p + "ffn_down_shexp.weight", {F, H}, det_weights(F * H, ++seed));
    }

    s1.kv_u32("split.tensors.count", uint32_t(s2.tensors.size()));
    const std::string stem = dir + (iq_size_classes ? "/ds41_tier_2s-" :
        iq ? (mixed_float0 ? "/ds41_mix_2s-" : (dense_bf16 ? "/ds41_iq_bf16_2s-" : "/ds41_iq_2s-")) : "/ds41_2s-");
    const std::string p1 = stem + "00001-of-00002.gguf";
    const std::string p2 = stem + "00002-of-00002.gguf";
    s1.write(p1);
    s2.write(p2);
    return p1;
}

#ifdef DS41_TEST_CUDA
std::vector<float> gpu_logits(Engine &engine) {
    std::vector<float> out(engine.vocab());
    const auto status = cudaMemcpy(out.data(), engine.logits(), out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return out;
}

void compare_gpu(const std::vector<float> &got, const float *expected, float tolerance, const std::string &label) {
    float error = 0.f;
    for (size_t i = 0; i < got.size(); ++i)
        error = std::isfinite(got[i]) ? std::max(error, std::abs(got[i] - expected[i])) : INFINITY;
    std::fprintf(stderr, "%s: max absolute difference %.6g\n", label.c_str(), error);
    check(error <= tolerance, label);
}

void test_cuda_parity(const GgufFile &g, const Ds41Config &cfg) {
    const auto cut2 = ds41_cut(cfg, 2), cut4 = ds41_cut(cfg, 4), cut5 = ds41_cut(cfg, 5);
    check(cut2.kv == std::vector<int>{1} && cut2.topk && cut2.index_keys.empty(), "ratio-2 KV and IDs cross cut 2");
    check(ds41_cut(cfg, 3).clean(), "cut 3 does not need compressed state");
    check(cut4.kv == std::vector<int>{3} && cut4.index_keys == cut4.kv && cut4.topk && cut4.candidates,
          "cut 4 relays compressed state through a consumer-only rank");
    check(cut5.kv == cut4.kv && cut5.index_keys == cut4.index_keys && !cut5.topk && cut5.candidates,
          "cut 5 recomputes top-k using remote keys and candidates");
    std::vector<uint32_t> ids(73);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 13 + i / 3) % cfg.vocab);
    const std::vector<int32_t> signed_ids(ids.begin(), ids.end());
    for (auto quant : {Ds41ActQuant::None, Ds41ActQuant::Reference}) {
        Ds41CpuRef cpu(g, cfg, quant);
        const auto expected = cpu.forward_sequence(signed_ids);
        auto gpu = make_ds41_engine(g, cfg, 96, {0, uint32_t(cfg.n_layer)}, {}, 0, quant == Ds41ActQuant::Reference);
        gpu->prefill_state({ids.begin(), ids.begin() + 5}, 0);
        gpu->prefill_state({ids.begin() + 5, ids.end() - 1}, 5);
        const auto next = gpu->step(ids.back(), uint32_t(ids.size() - 1), true, nullptr);
        const float *last = expected.data() + (ids.size() - 1) * cfg.vocab;
        const float tol = quant == Ds41ActQuant::None ? 3e-5f : 5e-4f;
        compare_gpu(gpu_logits(*gpu), last, tol, "CPU -> CUDA chunked window/Engram/compression");
        check(next == uint32_t(std::max_element(last, last + cfg.vocab) - last), "CPU/CUDA greedy token agrees");
        gpu->spec_begin(ids, 1, 0);
        compare_gpu(gpu_logits(*gpu), last, tol, "CPU -> CUDA after prompt restart");
        std::vector<float> capture(size_t(cfg.n_layer) * cfg.hidden);
        gpu->step(ids[0], 0, false, capture.data());
        double mean_square = 0.0;
        for (auto v = capture.end() - cfg.hidden; v != capture.end(); ++v) mean_square += double(*v) * *v;
        check(std::abs(mean_square / cfg.hidden - 1.0) < 1e-4, "capture ends with the normalized head input");
    }
}

void test_cuda_mhc_decode(GgufFile g, const Ds41Config &cfg, const std::vector<uint32_t> &ids, size_t budget) {
    // Alternate FP32/FP32 and FP32/BF16 mHC pairs. Use a different layer's
    // same-shaped projection so swapping attention and FFN weights is observable.
    for (int l = 0; l + 1 < cfg.n_layer; l += 2)
        g.tensors.at("blk." + std::to_string(l) + ".hc_ffn_fn.weight") =
            g.tensors.at("blk." + std::to_string(l + 1) + ".hc_attn_fn.weight");
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    auto ref = make_ds41_engine(g, cfg, 24, range, {}, budget, false);
    auto gpu = make_ds41_engine(g, cfg, 24, range, {}, budget, false);
    auto &serial = static_cast<Ds41Cuda &>(*ref);
    auto &decode = static_cast<Ds41Cuda &>(*gpu);

    // Trigger the host width guard after attention mHC prepare but before post.
    // Layer 2 follows two routed layers and has no pending Engram upload.
    decode.prefill_state({ids[0], ids[1]}, 0);
    check(decode.prefix_reuse(0, ids) == 2, "mHC prefix available before fault");
    auto &qa = decode.local.at(2).qa.mat;
    if (!qa.fmt) throw std::logic_error("expected BF16 QA for the projection guard");
    const int cols = qa.cols;
    qa.cols = int(decode.input_half_elems) + 1;
    bool guarded = false;
    try {
        decode.step(ids[2], 2, false, nullptr);
    } catch (const std::runtime_error &e) {
        if (std::string(e.what()).find("projection width exceeds input_half buffer") == std::string::npos) throw;
        guarded = true;
    }
    qa.cols = cols;
    check(guarded && decode.prefix_reuse(0, ids) == 0, "failed mHC decode invalidates the prefix");
    check_throws([&] { decode.step(ids[2], 2, false, nullptr); }, "failed mHC decode requires restart");

    // One-token prefill is the serial oracle. Capture reads each layer's
    // carried pre; also run without intermediate copies that could mask a race.
    auto exact = [](const std::vector<float> &a, const std::vector<float> &b) {
        return a.size() == b.size() && std::all_of(a.begin(), a.end(), [](float v) { return std::isfinite(v); }) &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    auto run_mhc_parity = [&](int fake_sm) {
        const int saved_s = serial.sm_count, saved_d = decode.sm_count;
        if (fake_sm > 0) serial.sm_count = decode.sm_count = fake_sm;
        const std::string tag = fake_sm > 0 ? (" (sm_count=" + std::to_string(fake_sm) + ")") : "";
        for (uint32_t p = 0; p < ids.size(); ++p) {
            std::vector<float> want(size_t(cfg.n_layer) * cfg.hidden, NAN), got = want;
            const bool capture = p % 2 == 0;
            // Restart on the same buffers before doing any work on the reference.
            const auto next = decode.step(ids[p], p, true, capture ? got.data() : nullptr);
            const auto token = serial.forward(&ids[p], int(p), 1, true, want.data(), /*is_prefill=*/true);
            const auto pos = " at position " + std::to_string(p) + tag;
            if (capture) check(exact(want, got), "mHC hidden bits" + pos);
            check(next == token && exact(gpu_logits(serial), gpu_logits(decode)), "mHC token and logits" + pos);
        }
        serial.sm_count = saved_s;
        decode.sm_count = saved_d;
    };
    run_mhc_parity(0);
    run_mhc_parity(36);  // RTX 5060 Ti (36 SMs): ceil(72/24)=3
    run_mhc_parity(20);  // <=24-SM GPU: w.rows >= sm_count (unsplit vs split-K)
}

std::string test_cuda_expert_budgets(const std::string &dir, uint64_t multiplier) {
    const std::string iq_path = write_2shard_ds41_fixture<true>(dir, multiplier);
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    g_failures += ds41_cuda_candidate_stride_test(g, cfg);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const size_t one_slot = size_t(cfg.ff_exp) * (2 * 52 + 68);
    auto bounded = make_ds41_engine(g, cfg, 24, range, {}, cfg.n_layer * cfg.n_experts_used * one_slot, false);
    auto full = make_ds41_engine(g, cfg, 24, range, {}, cfg.n_layer * cfg.n_experts * one_slot, false);
    const std::vector<uint32_t> ids = {3, 5, 6, 9, 10, 4, 17, 15, 11, 19, 8, 6};
    bounded->spec_begin(ids, 1, 0);
    full->spec_begin(ids, 1, 0);
    compare_gpu(gpu_logits(*bounded), gpu_logits(*full).data(), 0.f, "IQ1_S/IQ2_XXS bounded and full bank logits");
    // Several expert waves per layer on a slow stream: no wave may overwrite slot IDs an earlier one still has to upload.
    for (int round = 0; round < 3; ++round) {
        bounded->spec_abort(0);  // read the whole prompt again
        check(with_stalled_stream(static_cast<Ds41Cuda &>(*bounded).s(), [&] { bounded->spec_begin(ids, 1, 0); }), "stream stalled");
        compare_gpu(gpu_logits(*bounded), gpu_logits(*full).data(), 0.f, "bounded expert waves on a stalled stream");
    }
    Ds41CpuRef cpu(g, cfg, Ds41ActQuant::None);
    const auto expected = cpu.forward_sequence({ids.begin(), ids.end()});
    compare_gpu(gpu_logits(*bounded), expected.data() + (ids.size() - 1) * cfg.vocab, 0.02f,
                "IQ1_S/IQ2_XXS CPU -> CUDA logits");

    // Layer-major MMQ grouped prefill (N > kDs41Chunk = 64): verify active window, bit-exact bounded vs full,
    // multi-window (total > pf_window), and prefill_state(pos > 0) continuation.
    auto lm_bounded = make_ds41_engine(g, cfg, 192, range, {}, cfg.n_layer * cfg.n_experts_used * one_slot, false);
    auto lm_full = make_ds41_engine(g, cfg, 192, range, {}, cfg.n_layer * cfg.n_experts * one_slot, false);
    check(ds41_prefill_window(*lm_bounded) >= 128 && ds41_prefill_window(*lm_full) >= 128,
          "layer-major prefill window enabled for IQ1_S/IQ2_XXS");
    std::vector<uint32_t> long_ids(136);
    for (size_t i = 0; i < long_ids.size(); ++i) long_ids[i] = uint32_t((i * 7 + i / 5 + 3) % cfg.vocab);
    lm_bounded->spec_begin(long_ids, 1, 0);
    lm_full->spec_begin(long_ids, 1, 0);
    const auto b_lg = gpu_logits(*lm_bounded);
    const auto f_lg = gpu_logits(*lm_full);
    compare_gpu(b_lg, f_lg.data(), 0.f, "IQ1_S/IQ2_XXS layer-major bounded vs full bank logits");
    const auto lm_cpu = cpu.forward_sequence({long_ids.begin(), long_ids.end()});
    const float *lm_last = lm_cpu.data() + (long_ids.size() - 1) * cfg.vocab;
    // MMQ uses int8 activation quantization across 6 layers of IQ1_S/IQ2_XXS (~0.05 max abs diff vs FP32 CPU).
    compare_gpu(b_lg, lm_last, 0.06f, "IQ1_S/IQ2_XXS layer-major CPU -> CUDA logits");
    check(std::max_element(b_lg.begin(), b_lg.end()) - b_lg.begin() ==
              std::max_element(lm_last, lm_last + cfg.vocab) - lm_last,
          "IQ1_S/IQ2_XXS layer-major CPU/CUDA greedy token agrees");

    // Multi-window layer-major (136 tokens across 128 + 8 windows): clear prefix cache so it runs full multi-window from 0.
    lm_bounded->spec_abort(0);
    ds41_set_prefill_window(*lm_bounded, 128);
    check(ds41_prefill_window(*lm_bounded) == 128, "ds41_set_prefill_window shrinks window to 128");
    lm_bounded->spec_begin(long_ids, 1, 0);
    const auto mw_lg = gpu_logits(*lm_bounded);
    compare_gpu(mw_lg, f_lg.data(), 1e-3f, "IQ1_S/IQ2_XXS multi-window layer-major logits");
    check(std::max_element(mw_lg.begin(), mw_lg.end()) - mw_lg.begin() ==
              std::max_element(f_lg.begin(), f_lg.end()) - f_lg.begin(),
          "IQ1_S/IQ2_XXS multi-window greedy token matches single-window");

    // prefill_state(pos > 0) continuation through layer-major (5 chunk + 130 layer-major + 1 step).
    lm_bounded->prefill_state({long_ids.begin(), long_ids.begin() + 5}, 0);
    lm_bounded->prefill_state({long_ids.begin() + 5, long_ids.end() - 1}, 5);
    lm_bounded->step(long_ids.back(), uint32_t(long_ids.size() - 1), true, nullptr);
    lm_full->prefill_state({long_ids.begin(), long_ids.begin() + 5}, 0);
    lm_full->prefill_state({long_ids.begin() + 5, long_ids.end() - 1}, 5);
    lm_full->step(long_ids.back(), uint32_t(long_ids.size() - 1), true, nullptr);
    const auto cont_b = gpu_logits(*lm_bounded);
    const auto cont_f = gpu_logits(*lm_full);
    compare_gpu(cont_b, cont_f.data(), 1e-3f, "IQ1_S/IQ2_XXS layer-major prefill_state(pos>0) bounded vs full");
    check(std::max_element(cont_b.begin(), cont_b.end()) - cont_b.begin() ==
              std::max_element(cont_f.begin(), cont_f.end()) - cont_f.begin(),
          "IQ1_S/IQ2_XXS prefill_state(pos>0) greedy token matches");
    compare_gpu(cont_b, lm_cpu.data() + (long_ids.size() - 1) * cfg.vocab, 0.03f,
                "IQ1_S/IQ2_XXS layer-major prefill_state(pos>0) CPU -> CUDA");

    // B2 coverage: > 256 tokens (exercises Pass 2 super-chunk d=256, fit_comp fallback, multi-window, odd wpos,
    // persistent Ds41PrefillWork reuse) with BF16 dense weights (exercises already_dequantized=true on Engram and iq).
    {
        const auto gb = gguf_open(write_2shard_ds41_fixture<true, false, true>(dir, multiplier));
        const auto cfgb = ds41_parse_config(gb);
        test_cuda_mhc_decode(gb, cfgb, ids, cfgb.n_layer * cfgb.n_experts_used * one_slot);
        std::vector<uint32_t> long320(320);
        for (size_t i = 0; i < long320.size(); ++i) long320[i] = uint32_t((i * 11 + i / 7 + 1) % cfgb.vocab);
        auto lm = make_ds41_engine(gb, cfgb, 640, range, {}, cfgb.n_layer * cfgb.n_experts_used * one_slot, false);
        auto tm = make_ds41_engine(gb, cfgb, 640, range, {}, cfgb.n_layer * cfgb.n_experts * one_slot, false);
        check(ds41_prefill_window(*lm) >= 320, "B2 BF16 single-window covers full 320-token prompt");
        ds41_set_prefill_window(*tm, 0);
        check(ds41_prefill_window(*tm) == 0, "ds41_set_prefill_window(0) forces token-major path");
        lm->spec_begin(long320, 1, 0);
        const auto lm_lg = gpu_logits(*lm);
        tm->spec_begin(long320, 1, 0);
        const auto tm_lg = gpu_logits(*tm);
        compare_gpu(lm_lg, tm_lg.data(), 0.08f, "B2 BF16 320-tok layer-major (d>256 + already_dequantized) vs token-major");
        check(std::max_element(lm_lg.begin(), lm_lg.end()) - lm_lg.begin() ==
                  std::max_element(tm_lg.begin(), tm_lg.end()) - tm_lg.begin(),
              "B2 BF16 320-tok layer-major greedy token matches token-major");

        // Second prefill on same engine (reuses persistent Ds41PrefillWork) with odd wpos=5 and window=256 (multi-window).
        ds41_set_prefill_window(*lm, 256);
        lm->prefill_state({long320.begin(), long320.begin() + 5}, 0);
        lm->prefill_state({long320.begin() + 5, long320.end() - 1}, 5);
        lm->step(long320.back(), uint32_t(long320.size() - 1), true, nullptr);
        const auto cont320 = gpu_logits(*lm);
        compare_gpu(cont320, tm_lg.data(), 0.03f, "B2 BF16 320-tok odd-wpos multi-window continuation vs token-major");
        check(std::max_element(cont320.begin(), cont320.end()) - cont320.begin() ==
                  std::max_element(tm_lg.begin(), tm_lg.end()) - tm_lg.begin(),
              "B2 BF16 320-tok continuation greedy token matches token-major");
    }

    // Mixed float (layer 0 MXFP4) + IQ1_S/IQ2_XXS (layers 1..5) layer-major prefill (N > 64).
    {
        const auto gm = gguf_open(write_2shard_ds41_fixture<true, true>(dir, multiplier));
        const auto cfgm = ds41_parse_config(gm);
        auto mix_b = make_ds41_engine(gm, cfgm, 192, range, {}, (cfgm.n_layer - 1) * cfgm.n_experts_used * one_slot, false);
        auto mix_f = make_ds41_engine(gm, cfgm, 192, range, {}, (cfgm.n_layer - 1) * cfgm.n_experts * one_slot, false);
        check(ds41_prefill_window(*mix_b) >= 128, "mixed float+IQ enables layer-major window");
        mix_b->spec_begin(long_ids, 1, 0);
        mix_f->spec_begin(long_ids, 1, 0);
        const auto mb_lg = gpu_logits(*mix_b);
        compare_gpu(mb_lg, gpu_logits(*mix_f).data(), 0.f, "mixed MXFP4+IQ layer-major bounded vs full");
        Ds41CpuRef cpum(gm, cfgm, Ds41ActQuant::None);
        const auto m_cpu = cpum.forward_sequence({long_ids.begin(), long_ids.end()});
        const float *m_last = m_cpu.data() + (long_ids.size() - 1) * cfgm.vocab;
        compare_gpu(mb_lg, m_last, 0.06f, "mixed MXFP4+IQ layer-major CPU -> CUDA");
        check(std::max_element(mb_lg.begin(), mb_lg.end()) - mb_lg.begin() ==
                  std::max_element(m_last, m_last + cfgm.vocab) - m_last,
              "mixed MXFP4+IQ layer-major CPU/CUDA greedy token agrees");
    }
    return iq_path;
}

void test_cuda_split(const std::string &path, uint32_t cut, int port) {
    const std::string label = cut ? "manual split at " + std::to_string(cut) : "automatic split";
    std::vector<uint32_t> ids(73);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 13 + i / 3) % 24);
    const auto g = gguf_open(path);
    const auto cfg = ds41_parse_config(g);
    Ds41CpuRef cpu(g, cfg, Ds41ActQuant::Reference);
    std::vector<int32_t> prompt(ids.begin(), ids.end());
    const auto expected = cpu.forward_sequence(prompt);
    const float *last = expected.data() + (ids.size() - 1) * cfg.vocab;
    const uint32_t first = uint32_t(std::max_element(last, last + cfg.vocab) - last);
    prompt.push_back(int32_t(first));
    const auto decoded = cpu.forward_sequence(prompt);
    const auto begin = decoded.end() - cfg.vocab;
    const uint32_t second = uint32_t(std::max_element(begin, decoded.end()) - begin);
    EngineOptions options;
    options.split_layers = true;
    options.tp_world = 2;
    options.tp_port = port;
    options.exact = false;
    options.prompt_cache_set = true;
    if (cut) options.split_at = {cut};
    auto peer = std::async(std::launch::async, [&] {
        EngineOptions follower = options;
        follower.tp_rank = 1;
        follower.tp_peer = "127.0.0.1";
        const auto status = cudaSetDevice(1);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        Model model(path, "", 96, 1, follower);
        model.follow();
    });
    {
        Model model(path, "", 96, 1, options);
        model.prefill_state({ids.begin(), ids.begin() + 5}, 0);
        check(model.prefix_reuse(0, ids) == 0, label + " honors --prompt-cache off");
        model.set_ignore_eos(true);
        model.spec_begin(ids, 2, 0);
        std::vector<float> logits;
        check(model.first_logits(logits) && logits.size() == size_t(cfg.vocab), label + " returns logits on rank 0");
        compare_gpu(logits, last, 5e-4f, label);
        check(model.spec_advance() && model.spec_tokens(0) == std::vector<uint32_t>{first, second}, label + " CPU/GPU greedy decode");
    }
    peer.get();
}

void test_cuda_split_iq(const std::string &path, uint32_t cut, int port) {
    const std::string label = "IQ layer-major split at " + (cut ? std::to_string(cut) : std::string("auto"));
    const auto g = gguf_open(path);
    const auto cfg = ds41_parse_config(g);
    std::vector<uint32_t> ids(136);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 7 + i / 5 + 3) % cfg.vocab);
    auto single = make_ds41_engine(g, cfg, 192, {0, uint32_t(cfg.n_layer)}, {}, 0, true);
    check(ds41_prefill_window(*single) >= 128, label + " single-GPU layer-major enabled");
    single->set_ignore_eos(true);
    single->spec_begin(ids, 2, 0);
    const auto ref_logits = gpu_logits(*single);
    check(single->spec_advance(), label + " single-GPU advance");
    const auto ref_tokens = single->spec_tokens(0);
    single.reset();

    EngineOptions options;
    options.split_layers = true;
    options.tp_world = 2;
    options.tp_port = port;
    if (cut) options.split_at = {cut};
    auto peer = std::async(std::launch::async, [&] {
        EngineOptions follower = options;
        follower.tp_rank = 1;
        follower.tp_peer = "127.0.0.1";
        const auto status = cudaSetDevice(1);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        Model model(path, "", 192, 1, follower);
        model.follow();
    });
    {
        Model model(path, "", 192, 1, options);
        model.set_ignore_eos(true);
        model.spec_begin(ids, 2, 0);
        std::vector<float> logits;
        check(model.first_logits(logits) && logits.size() == size_t(cfg.vocab), label + " returns logits on rank 0");
        compare_gpu(logits, ref_logits.data(), 0.f, label + " logits vs single-GPU");
        check(model.spec_advance() && model.spec_tokens(0) == ref_tokens, label + " greedy decode matches single-GPU");
    }
    peer.get();
}

void test_cuda_cancel_and_progress(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    auto engine = make_ds41_engine(g, cfg, 384, {0, uint32_t(cfg.n_layer)}, {}, 0, true, 0, nullptr, false);
    check(ds41_prefill_window(*engine) >= 128, "single-GPU cancel test has layer-major enabled");
    engine->set_ignore_eos(true);

    // 1. Multi-window layer-major path (pf_window=128, 192 tokens -> 2 windows: 128 + 64).
    ds41_set_prefill_window(*engine, 128);
    std::vector<uint32_t> ids_lm(192);
    for (size_t i = 0; i < ids_lm.size(); ++i) ids_lm[i] = uint32_t((i * 5 + 3) % cfg.vocab);
    std::vector<std::pair<uint32_t, uint32_t>> events;
    {
        PrefillObservation obs([&](uint32_t done, uint32_t total, uint32_t cached) {
            check(cached == 0 && total == ids_lm.size() && done <= total, "layer-major progress bounds");
            events.push_back({done, total});
        });
        engine->spec_begin(ids_lm, 2, 0);
    }
    check(!events.empty() && events.back().first == ids_lm.size(), "layer-major progress reaches prompt size");
    for (size_t i = 1; i < events.size(); ++i)
        check(events[i].first >= events[i - 1].first, "layer-major progress monotonic");
    const auto ref_lm_logits = gpu_logits(*engine);
    check(engine->spec_advance(), "layer-major baseline advance");
    const auto ref_lm_tokens = engine->spec_tokens(0);

    // Cancel in Window 1 (after Window 0 has finished!) while observer is active.
    std::atomic<bool> in_win1{false};
    bool cancelled = false;
    try {
        PrefillObservation obs([&](uint32_t done, uint32_t, uint32_t) {
            if (done > 128 && done < ids_lm.size()) in_win1.store(true, std::memory_order_relaxed);
        });
        PrefillCancellation cancel([&] { return in_win1.load(std::memory_order_relaxed); });
        engine->spec_begin(ids_lm, 2, 0);
    } catch (const PrefillCancelled &) {
        cancelled = true;
    }
    check(cancelled && in_win1.load(), "single-GPU multi-window cancel trips in window 1");
    check_throws([&] { (void)engine->step(ids_lm[0], 128, true, nullptr); },
                 "cancelled single-GPU engine refuses continuation at window-0 position");
    check_throws([&] { (void)engine->step(ids_lm[0], uint32_t(ids_lm.size()), true, nullptr); },
                 "cancelled single-GPU engine refuses continuation at previously valid position");
    engine->spec_abort(0);
    engine->spec_begin(ids_lm, 2, 0);
    compare_gpu(gpu_logits(*engine), ref_lm_logits.data(), 0.f, "single-GPU multi-window recovery logits");
    check(engine->spec_advance() && engine->spec_tokens(0) == ref_lm_tokens, "single-GPU multi-window recovery decode");

    // 2. Multi-chunk path (pf_window=0, 160 tokens -> 3 chunks: 64 + 64 + 32):
    // throwing observer isolation, mid-chunk-1 cancel, prefill_state cancel, exact recovery.
    ds41_set_prefill_window(*engine, 0);
    std::vector<uint32_t> ids_ch(160);
    for (size_t i = 0; i < ids_ch.size(); ++i) ids_ch[i] = uint32_t((i * 7 + 1) % cfg.vocab);
    events.clear();
    {
        PrefillObservation obs([&](uint32_t done, uint32_t total, uint32_t cached) {
            check(cached == 0 && total == ids_ch.size() && done <= total, "chunked progress bounds");
            events.push_back({done, total});
            if (done == 64) throw std::runtime_error("observer failure must be isolated");
        });
        engine->spec_begin(ids_ch, 2, 0);
    }
    check(events.size() == 3 && events.back().first == ids_ch.size(), "chunked progress fires all 3 chunks despite throwing observer");
    const auto ref_ch_logits = gpu_logits(*engine);
    check(engine->spec_advance(), "chunked baseline advance");
    const auto ref_ch_tokens = engine->spec_tokens(0);

    std::atomic<bool> past_chunk0{false};
    cancelled = false;
    try {
        PrefillObservation obs([&](uint32_t done, uint32_t, uint32_t) {
            if (done >= 64) past_chunk0.store(true, std::memory_order_relaxed);
        });
        PrefillCancellation cancel([&] { return past_chunk0.load(std::memory_order_relaxed); });
        engine->prefill_state(ids_ch, 0);
    } catch (const PrefillCancelled &) {
        cancelled = true;
    }
    check(cancelled && past_chunk0.load(), "single-GPU multi-chunk prefill_state cancel trips in chunk 1");
    engine->spec_abort(0);
    engine->spec_begin(ids_ch, 2, 0);
    compare_gpu(gpu_logits(*engine), ref_ch_logits.data(), 0.f, "single-GPU multi-chunk recovery logits");
    check(engine->spec_advance() && engine->spec_tokens(0) == ref_ch_tokens, "single-GPU multi-chunk recovery decode");
    std::fprintf(stderr, "ds41 test: single-GPU multi-window & multi-chunk cancel & progress OK\n");
}

void test_cuda_prefix_cache(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    auto engine = make_ds41_engine(g, cfg, 512, {0, uint32_t(cfg.n_layer)}, {}, 0, true);
    auto ref_eng = make_ds41_engine(g, cfg, 512, {0, uint32_t(cfg.n_layer)}, {}, 0, true);
    engine->set_ignore_eos(true);
    ref_eng->set_ignore_eos(true);

    // Part A: exact same-path (token-major, pf_window=0) prefix reuse must be near-zero (< 1e-4) including
    // Engram history rewind, ratio=2 even alignment, SWA ring preservation, and decode step continuation.
    ds41_set_prefill_window(*engine, 0);
    ds41_set_prefill_window(*ref_eng, 0);
    std::vector<uint32_t> p1(136);
    for (size_t i = 0; i < p1.size(); ++i) p1[i] = uint32_t((i * 5 + 3) % cfg.vocab);
    engine->spec_begin(p1, 5, 0);
    for (int s = 0; s < 3; ++s) check(engine->spec_advance(), "prefix turn 1 advance");
    const auto gen1 = engine->spec_tokens(0);
    check(gen1.size() == 4, "prefix turn 1 generated 4 tokens");

    // Turn 2a: multi-turn continuation (p1 + 3 stepped tokens + 19 new tokens -> align odd 139 -> even 138).
    std::vector<uint32_t> p2 = p1;
    p2.insert(p2.end(), gen1.begin(), gen1.begin() + 3);
    for (int i = 0; i < 19; ++i) p2.push_back(uint32_t((i * 7 + 2) % cfg.vocab));
    const uint32_t r2 = engine->prefix_reuse(0, p2);
    check(r2 == 138, "prefix turn 2a aligns odd match 139 down to even 138");
    uint32_t seen_cached = 0, seen_done = 0;
    {
        PrefillObservation obs([&](uint32_t done, uint32_t total, uint32_t cached) {
            check(total == p2.size() && cached == r2 && done >= cached && done <= total, "prefix turn 2a progress bounds");
            seen_cached = cached;
            seen_done = done;
        });
        engine->spec_begin(p2, 2, 0);
    }
    check(seen_cached == r2 && seen_done == p2.size(), "prefix turn 2a observer reported cached and final done");
    const auto l2_cached = gpu_logits(*engine);
    check(engine->spec_advance(), "prefix turn 2a advance");
    const auto t2_cached = engine->spec_tokens(0);

    ref_eng->spec_begin(p2, 2, 0);
    compare_gpu(l2_cached, gpu_logits(*ref_eng).data(), 1e-4f, "prefix turn 2a exact cached vs cold logits");
    check(ref_eng->spec_advance() && ref_eng->spec_tokens(0) == t2_cached, "prefix turn 2a exact cached vs cold decode");

    // Turn 2c: divergence inside cached prefix (rewind within SWA ring slack) + Engram history rewind.
    std::vector<uint32_t> p4(p2.begin(), p2.begin() + 100);
    for (int i = 0; i < 24; ++i) p4.push_back(uint32_t((p2[100 + i] + 1) % cfg.vocab));
    const uint32_t r4 = engine->prefix_reuse(0, p4);
    check(r4 == 100, "prefix turn 2c reuses 100 tokens before divergence");
    engine->spec_begin(p4, 2, 0);
    const auto l4_cached = gpu_logits(*engine);
    ref_eng->spec_abort(0);
    ref_eng->spec_begin(p4, 2, 0);
    compare_gpu(l4_cached, gpu_logits(*ref_eng).data(), 1e-4f, "prefix turn 2c rewind exact cached vs cold logits");

    // Part B: layer-major prefix reuse (both Turn 1 and Turn 2b fresh tail > 64 run layer-major MMQ).
    auto lm_eng = make_ds41_engine(g, cfg, 512, {0, uint32_t(cfg.n_layer)}, {}, 0, true);
    auto lm_ref = make_ds41_engine(g, cfg, 512, {0, uint32_t(cfg.n_layer)}, {}, 0, true);
    lm_eng->set_ignore_eos(true);
    lm_ref->set_ignore_eos(true);
    lm_eng->spec_begin(p2, 2, 0);
    std::vector<uint32_t> p3 = p2;
    for (int i = 0; i < 136; ++i) p3.push_back(uint32_t((i * 3 + 11) % cfg.vocab));
    const uint32_t r3 = lm_eng->prefix_reuse(0, p3);
    check(r3 == p2.size(), "prefix turn 2b reuses full p2");
    seen_cached = seen_done = 0;
    {
        PrefillObservation obs([&](uint32_t done, uint32_t total, uint32_t cached) {
            check(total == p3.size() && cached == r3 && done >= cached && done <= total, "prefix turn 2b progress bounds");
            seen_cached = cached;
            seen_done = done;
        });
        lm_eng->spec_begin(p3, 2, 0);
    }
    check(seen_cached == r3 && seen_done == p3.size(), "prefix turn 2b layer-major observer");
    const auto l3_cached = gpu_logits(*lm_eng);
    lm_ref->spec_begin(p3, 2, 0);
    compare_gpu(l3_cached, gpu_logits(*lm_ref).data(), 1e-3f, "prefix turn 2b layer-major cached vs cold logits");

    // Cancel clears prefix cache cleanly.
    lm_eng->spec_abort(0);
    check(lm_eng->prefix_reuse(0, p3) == 0, "spec_abort clears prefix cache");
    std::fprintf(stderr, "ds41 test: single-GPU prefix cache OK\n");
}

void test_cuda_prefix_ring_wrap(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    auto engine = make_ds41_engine(g, cfg, 1280, range, {}, 0, true);
    auto cold = make_ds41_engine(g, cfg, 1280, range, {}, 0, true);
    for (auto *e : {engine.get(), cold.get()}) {
        e->set_ignore_eos(true);
        ds41_set_prefill_window(*e, 0);
    }

    // At 1088 tokens the SWA ring (window + 1024) has overwritten rows needed by the second shortening.
    std::vector<uint32_t> ids(1088);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 11 + i / 7 + 1) % cfg.vocab);
    engine->spec_begin(ids, 1, 0);

    for (const auto &[size, reuse] : {std::pair{128u, 126u}, std::pair{48u, 0u}}) {
        ids.resize(size);
        const std::string label = "wrapped prefix shortening to " + std::to_string(size);
        const uint32_t actual = engine->prefix_reuse(0, ids);
        engine->spec_begin(ids, 1, 0);
        cold->spec_abort(0);
        cold->spec_begin(ids, 1, 0);
        compare_gpu(gpu_logits(*engine), gpu_logits(*cold).data(), 1e-4f, label + " logits vs cold");
        check(engine->spec_tokens(0) == cold->spec_tokens(0), label + " argmax vs cold");
        check(actual == reuse, label + " reusable tokens");
    }
    ids.push_back(1);
    check(engine->prefix_reuse(0, ids) == 48, "fresh prefill restores reuse after a wrapped ring");
}

void test_cuda_prefix_options(const std::string &path) {
    const std::vector<uint32_t> ids{3, 5, 7, 9, 11, 13, 15, 17, 19};
    struct Case { bool exact, cache_set, cache; uint32_t reuse; const char *label; };
    for (const auto &c : {Case{true, false, false, 0, "default exact"},
                          Case{false, true, false, 0, "explicit cache off"},
                          Case{true, true, true, 8, "explicit cache on"},
                          Case{false, false, false, 8, "exact off"}}) {
        EngineOptions options;
        options.exact = c.exact;
        options.prompt_cache_set = c.cache_set;
        options.prompt_cache = c.cache;
        Model model(path, "", 96, 1, options);
        model.prefill_state({ids.begin(), ids.end() - 1}, 0);
        const uint32_t reuse = model.prefix_reuse(0, ids);
        uint32_t cached = UINT32_MAX;
        {
            PrefillObservation obs([&](uint32_t, uint32_t, uint32_t from_cache) { cached = from_cache; });
            model.spec_begin(ids, 1, 0);
        }
        check(reuse == c.reuse && cached == c.reuse, std::string("single GPU prefix reuse: ") + c.label);
    }
}

void test_cuda_split_cancel(const std::string &iq_path, int port, uint32_t cut = 3) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    // Cut 4: cancel a compact 128 + 32 run; leave room for an 81-token extension of the recovery prompt.
    const uint32_t context = cut == 4 ? 191 : 312;
    std::vector<uint32_t> ids_mw(cut == 4 ? 160 : context), ids_lm(cut == 4 ? 108 : 136), ids_ch(48);
    for (size_t i = 0; i < ids_mw.size(); ++i) ids_mw[i] = uint32_t((i * 11 + 5) % cfg.vocab);
    for (size_t i = 0; i < ids_lm.size(); ++i) ids_lm[i] = uint32_t((i * 7 + 3) % cfg.vocab);
    for (size_t i = 0; i < ids_ch.size(); ++i) ids_ch[i] = uint32_t((i * 5 + 2) % cfg.vocab);

    EngineOptions options;
    options.split_layers = true;
    options.tp_world = 2;
    options.tp_port = port;
    options.split_at = {cut};
    options.prompt_cache = options.prompt_cache_set = true;
    auto peer = std::async(std::launch::async, [&] {
        EngineOptions follower = options;
        follower.tp_rank = 1;
        follower.tp_peer = "127.0.0.1";
        const auto status = cudaSetDevice(1);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        Model model(iq_path, "", context, 1, follower);
        model.follow();
    });
    {
        Model model(iq_path, "", context, 1, options);
        model.set_ignore_eos(true);
        check(model.context() == context, "split preserves full context");
        if (cut == 4) g_failures += ds41_cuda_candidate_stride_test(g, cfg, &model);

        // Baseline layer-major run + live progress check (must report intermediate layer progress < total and reach total)
        std::vector<uint32_t> seen;
        {
            PrefillObservation obs([&](uint32_t done, uint32_t total, uint32_t cached) {
                check(cached == 0 && total == ids_lm.size() && done <= total, "2-GPU progress bounds");
                seen.push_back(done);
            });
            model.spec_begin(ids_lm, 2, 0);
        }
        check(seen.size() >= 2 && seen.front() > 0 && seen.front() <= ids_lm.size() / cfg.n_layer && seen.back() == ids_lm.size(),
              "2-GPU layer-major active with per-layer progress reaching prompt size");
        std::vector<float> ref_logits;
        check(model.first_logits(ref_logits) && ref_logits.size() == size_t(cfg.vocab), "2-GPU baseline logits");
        check(model.spec_advance(), "2-GPU baseline advance");
        const auto ref_tokens = model.spec_tokens(0);

        // Cancel #1: multi-window pipelined cancel on 2 GPUs (Window 0 finishes on rank 0 -> NCCL relay -> cancel in Window 1!)
        model.spec_abort(0);
        uint32_t first_window_upper = 0;
        std::atomic<bool> in_win1{false};
        bool cancelled = false;
        try {
            PrefillObservation obs([&](uint32_t done, uint32_t total, uint32_t) {
                // The first rank-0 layer reports floor(window / layers).
                if (!first_window_upper) first_window_upper = (done + 1) * uint32_t(cfg.n_layer) - 1;
                if (done > first_window_upper && done < total) in_win1.store(true, std::memory_order_relaxed);
            });
            PrefillCancellation cancel([&] { return in_win1.load(std::memory_order_relaxed); });
            model.spec_begin(ids_mw, 2, 0);
        } catch (const PrefillCancelled &) {
            cancelled = true;
        }
        check(cancelled && in_win1.load(), "2-GPU multi-window prefill cancels cleanly in window 1");
        model.spec_abort(0);
        check(model.available(), "2-GPU link stays alive after multi-window cancel");

        // Cancel #2: prefill_state cancel on 2 GPUs (chunked path, 48 tokens)
        int checks = 0;
        cancelled = false;
        try {
            PrefillCancellation cancel([&] { return ++checks >= 2; });
            model.prefill_state(ids_ch, 0);
        } catch (const PrefillCancelled &) {
            cancelled = true;
        }
        check(cancelled, "2-GPU chunked prefill_state throws PrefillCancelled");
        model.spec_abort(0);
        check(model.available(), "2-GPU link stays alive after chunked cancel");

        // Recovery on the exact same 2-GPU session must be bit-exact
        model.spec_begin(ids_lm, 2, 0);
        std::vector<float> rec_logits;
        check(model.first_logits(rec_logits) && rec_logits.size() == size_t(cfg.vocab), "2-GPU recovery logits");
        compare_gpu(rec_logits, ref_logits.data(), 0.f, "2-GPU cancel recovery logits");
        check(model.spec_advance() && model.spec_tokens(0) == ref_tokens, "2-GPU cancel recovery decode");

        // 2-GPU prefix cache continuation on the exact same session (ids_lm + stepped token + 80 new tokens -> layer-major tail)
        std::vector<uint32_t> p2 = ids_lm;
        p2.push_back(ref_tokens[0]);
        for (int i = 0; i < 80; ++i) p2.push_back(uint32_t((i * 9 + 4) % cfg.vocab));
        const uint32_t r2 = model.prefix_reuse(0, p2);
        check(r2 == ids_lm.size(), "2-GPU prefix_reuse aligns an odd match down");
        uint32_t p2_cached = 0, p2_done = 0;
        {
            PrefillObservation obs([&](uint32_t done, uint32_t total, uint32_t cached) {
                check(total == p2.size() && cached == r2 && done >= cached && done <= total, "2-GPU prefix progress");
                p2_cached = cached;
                p2_done = done;
            });
            model.spec_begin(p2, 2, 0);
        }
        check(p2_cached == r2 && p2_done == p2.size(), "2-GPU prefix observer reported cached tokens");
        std::vector<float> p2_logits;
        check(model.first_logits(p2_logits) && p2_logits.size() == size_t(cfg.vocab), "2-GPU prefix logits");
        check(model.spec_advance(), "2-GPU prefix advance");
        const auto p2_tokens = model.spec_tokens(0);
        model.spec_abort(0);
        check(model.prefix_reuse(0, p2) == 0, "2-GPU spec_abort clears prefix cache");
        model.spec_begin(p2, 2, 0);
        std::vector<float> p2_cold;
        check(model.first_logits(p2_cold), "2-GPU cold reference logits");
        compare_gpu(p2_logits, p2_cold.data(), 1e-3f, "2-GPU prefix cached vs cold logits");
        check(model.spec_advance() && model.spec_tokens(0) == p2_tokens, "2-GPU prefix cached vs cold decode");
        g_failures += ds41_cuda_split_verify_test(model, cfg);
    }
    peer.get();
    std::fprintf(stderr, "ds41 test: 2-GPU multi-window split cancel & prefix cache OK\n");
}

void test_cuda_split_options(const std::string &path, int port, bool cache_mismatch) {
    auto rank = [&](int id) {
        EngineOptions options;
        options.split_layers = true;
        options.tp_world = 2;
        options.tp_rank = id;
        options.tp_peer = "127.0.0.1";
        options.tp_port = port;
        options.fit = cache_mismatch || id == 0;
        options.prompt_cache_set = cache_mismatch;
        options.prompt_cache = cache_mismatch && id == 0;
        const auto status = cudaSetDevice(id);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        try {
            Model model(path, "", cache_mismatch ? 96 : 96 + id, 1, options);
        } catch (const std::invalid_argument &e) {
            return std::string(e.what()).find("same context, fit settings") != std::string::npos;
        }
        return false;
    };
    auto peer = std::async(std::launch::async, rank, 1);
    const bool refused = rank(0);
    check(peer.get() && refused, cache_mismatch ? "both ranks reject mismatched prefix reuse before loading"
                                               : "both ranks reject mismatched context and fit before loading");
}

void test_cuda_split_mixed_engine(const std::string &path, const std::string &dir, int port) {
    const std::string other = dir + "/qwen35_handshake.gguf";
    GgufBuilder qwen;
    qwen.kv_str("general.architecture", "qwen35");
    qwen.write(other);
    auto rank = [&](int id) {
        EngineOptions options;
        options.split_layers = true;
        options.tp_world = 2;
        options.tp_rank = id;
        options.tp_peer = "127.0.0.1";
        options.tp_port = port;
        const auto status = cudaSetDevice(id);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        try {
            Model model(id == 0 ? other : path, "", 96, 1, options);
        } catch (const std::runtime_error &e) {
            const std::string error = e.what();
            return error.find(" runs build ") != std::string::npos && error.find("/ds41-v7") != std::string::npos;
        }
        return false;
    };
    auto peer = std::async(std::launch::async, rank, 1);
    const bool refused = rank(0);
    check(peer.get() && refused, "mixed engines fail at the control handshake");
}
#endif

}  // namespace

int main() {
#ifdef DS41_TEST_CUDA
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    skip_test_without_mma("DeepSeek-V4.1 CUDA parity");
#endif
    const std::string tmp_dir = (std::filesystem::temp_directory_path() /
                                 ("tqllm_ds41_test_" + std::to_string(os::process_id()))).string();
    std::filesystem::create_directories(tmp_dir);

    test_gguf_core_types(tmp_dir);
    test_tokenizer_deepseek3(tmp_dir);
    test_analytical_k1_unclamped(tmp_dir);
    test_exact_numerics_and_rounding(tmp_dir);

    // 2-shard DS4.1 fixture with >2^53 Engram multiplier and MXFP4 layer-0 experts on shard 2
    const uint64_t big_mult = (uint64_t(1) << 54) + 123456789ull;
    const std::string p1 = write_2shard_ds41_fixture(tmp_dir, big_mult);
    const GgufFile g = gguf_open(p1);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);
#ifdef DS41_TEST_CUDA
    test_cuda_parity(g, cfg);
    const std::string iq_path = test_cuda_expert_budgets(tmp_dir, big_mult);
    test_cuda_cancel_and_progress(iq_path);
    g_failures += ds41_cuda_serve_tests(iq_path);
    test_cuda_prefix_cache(iq_path);
    test_cuda_prefix_ring_wrap(iq_path);
    test_cuda_prefix_options(iq_path);
    if (devices >= 2 && device_caps(1).mma_m16n8) {
        const int base_port = 20000 + int(os::process_id() % 10000);
        test_cuda_split(p1, 0, base_port);
        test_cuda_split(p1, 2, base_port + 1);
        test_cuda_split(p1, 4, base_port + 2);
        test_cuda_split_options(p1, base_port + 3, false);
        test_cuda_split_mixed_engine(p1, tmp_dir, base_port + 4);
        test_cuda_split_iq(iq_path, 0, base_port + 5);
        test_cuda_split_iq(iq_path, 2, base_port + 6);
        test_cuda_split_iq(iq_path, 4, base_port + 7);
        test_cuda_split_cancel(iq_path, base_port + 8);
        test_cuda_split_options(p1, base_port + 9, true);
        test_cuda_split_cancel(iq_path, base_port + 10, 4);
        std::fprintf(stderr, "ds41 test: 2-GPU IQ candidate cut 4 completed\n");
    }
#endif
    check(g.tensors.at("per_layer_token_embd.weight").type == GGML_MXFP8_BLK, "2-shard Engram type-43 -> MXFP8_BLK");

    // Independent analytical Engram hash oracle with >2^53 multiplier (token=1 -> token_map[1]=1 != 0, prev=[5]):
    // exact uint64 gives (6, 14), whereas rounding big_mult through IEEE-754 double gives (0, 15).
    {
        const uint64_t t0 = 1ull, t1 = 5ull;
        const uint64_t expected_r1 = (t0 * big_mult) ^ (t1 * 4839876093313ull);
        const int64_t exp_col0 = static_cast<int64_t>((expected_r1 % 7ull) + 0ull);
        const int64_t exp_col1 = static_cast<int64_t>((expected_r1 % 11ull) + 7ull);
        std::vector<int64_t> step_h;
        ds41_engram_hash_step(cfg, 1, {5}, step_h);
        check(step_h[0] == exp_col0 && step_h[1] == exp_col1, "Engram hash >2^53 (nonzero factor) matches analytical oracle");
    }

    // Schema rejection checks (in-memory mutated copies -- no duplicate model files needed)
    {
        GgufFile g_missing = g;
        g_missing.tensors.erase("blk.5.ffn_down_exps.weight");
        check_throws([&]() { ds41_validate_schema(g_missing, cfg); }, "missing tensor");

        GgufFile g_bad_rope = g;
        g_bad_rope.kv["deepseek41.attention.indexer.key_length"].num = 4;  // < rope_dim(8)
        check_throws([&]() { (void)ds41_parse_config(g_bad_rope); }, "rope_dim > indexer_head_dim");

        GgufFile g_neg_ratio = g;
        g_neg_ratio.kv["deepseek41.attention.compress_ratios"].arr[0] = -1;
        check_throws([&]() { (void)ds41_parse_config(g_neg_ratio); }, "negative compress_ratio");

        GgufFile g_zero_win = g;
        g_zero_win.kv["deepseek41.attention.sliding_window"].num = 0;
        check_throws([&]() { (void)ds41_parse_config(g_zero_win); }, "zero sliding_window");

        GgufFile g_bad_kv_heads = g;
        g_bad_kv_heads.kv["deepseek41.attention.head_count_kv"].num = 2;
        check_throws([&]() { (void)ds41_parse_config(g_bad_kv_heads); }, "head_count_kv != 1");

        GgufFile g_old_engram = g;
        g_old_engram.kv.erase("deepseek41.ple.layers");
        g_old_engram.kv["deepseek41.engram.layers"].arr = {1, 4};
        check_throws([&]() { (void)ds41_parse_config(g_old_engram); }, "unsupported engram.layers dialect");

        GgufFile g_short_tmap = g;
        g_short_tmap.kv["deepseek41.engram.token_map"].arr.resize(4);  // < vocab(24)
        check_throws([&]() { (void)ds41_parse_config(g_short_tmap); }, "short engram.token_map rejected");

        GgufFile g_unif_ff = g;
        g_unif_ff.kv["deepseek41.expert_feed_forward_length"].num = 0;
        g_unif_ff.kv["deepseek41.expert_feed_forward_length"].arr = {32, 32, 32, 32, 32, 32};
        check(ds41_parse_config(g_unif_ff).ff_exp == 32, "uniform array expert_feed_forward_length accepted");

        GgufFile g_nonunif_ff = g_unif_ff;
        g_nonunif_ff.kv["deepseek41.expert_feed_forward_length"].arr[2] = 64;
        check_throws([&]() { (void)ds41_parse_config(g_nonunif_ff); }, "nonuniform array expert_feed_forward_length rejected");
    }
    std::fprintf(stderr, "ds41 test: schema rejection checks OK\n");

    // Sequence vs incremental ring-buffer parity in BOTH Reference (FP8/FP4) and None (FP32) modes
    const std::vector<int32_t> tokens = {0, 5, 11, 3, 19, 7, 14};
    std::vector<float> seq_by_mode[2];
    for (int m = 0; m < 2; ++m) {
        const Ds41ActQuant mode = m == 0 ? Ds41ActQuant::Reference : Ds41ActQuant::None;
        Ds41CpuRef ref_seq(g, cfg, mode);
        seq_by_mode[m] = ref_seq.forward_sequence(tokens);
        const auto & logits_seq = seq_by_mode[m];
        check(logits_seq.size() == tokens.size() * static_cast<size_t>(cfg.vocab), "logits_seq size");

        Ds41CpuRef ref_inc(g, cfg, mode);
        std::vector<float> logits_inc;
        for (int32_t tok : tokens) {
            auto row = ref_inc.step(tok);
            logits_inc.insert(logits_inc.end(), row.begin(), row.end());
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < logits_seq.size(); ++i) {
            check(std::isfinite(logits_seq[i]) && std::isfinite(logits_inc[i]), "finite logits");
            max_diff = std::max(max_diff, std::fabs(logits_seq[i] - logits_inc[i]));
        }
        std::fprintf(stderr, "ds41 test: mode=%s sequence vs incremental max_abs_diff = %.3e\n",
                     m == 0 ? "ref" : "fp32", max_diff);
        check(max_diff < 1e-4f, "sequence == incremental parity");

        // Determinism on reset + replay
        ref_inc.reset();
        for (size_t t = 0; t < tokens.size(); ++t) {
            auto row = ref_inc.step(tokens[t]);
            for (int v = 0; v < cfg.vocab; ++v) {
                check(row[static_cast<size_t>(v)] == logits_inc[t * static_cast<size_t>(cfg.vocab) + static_cast<size_t>(v)],
                      "determinism across reset");
            }
        }
    }

    // Verify Reference (FP8/FP4) and None (FP32) produce genuinely distinct (rounding-active) logits (reusing above runs)
    {
        float max_delta = 0.0f;
        for (size_t i = 0; i < seq_by_mode[0].size(); ++i)
            max_delta = std::max(max_delta, std::fabs(seq_by_mode[0][i] - seq_by_mode[1][i]));
        check(max_delta > 1e-6f && max_delta < 0.5f, "Reference FP8/FP4 rounding is active and bounded");
    }

    // Real mid-step exception safety: erase a late layer tensor after constructing ref -> step() mutates layers 0..4
    // then throws at layer 5 -> subsequent step() MUST refuse until reset() -> restore & reset() recovers cleanly!
    {
        GgufFile g_mut = g;
        const auto saved_t = g_mut.tensors.at("blk.5.ffn_down_shexp.weight");
        Ds41CpuRef ref(g_mut, cfg, Ds41ActQuant::None);
        const auto first = ref.step(0);
        g_mut.tensors.erase("blk.5.ffn_down_shexp.weight");
        check_throws([&]() { (void)ref.step(5); }, "mid-step missing tensor throws");
        g_mut.tensors.emplace("blk.5.ffn_down_shexp.weight", saved_t);
        check_throws([&]() { (void)ref.step(5); }, "corrupted incremental state refuses step() before reset()");
        ref.reset();
        check(ref.step(0) == first, "reset() recovers cleanly after mid-step failure");
    }

    std::filesystem::remove_all(tmp_dir);
    if (g_failures > 0) {
        std::fprintf(stderr, "ds41 test: %d FAILED\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "ds41 test: ALL OK\n");
    return 0;
}
