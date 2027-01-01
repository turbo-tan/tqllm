// GPU parity test for Muse Glimmer: builds synthetic miniature Muse Glimmer GGUFs in a temp folder
// (BF16 unfused QKV, BF16 fused QKV, and Q8_0 quantized WeightFormat dispatch) and compares MuseEngine
// against the pure CPU FP32 reference MuseCpu across 5 steps (crossing SWA window n_swa=2 on 3 SWA + 1 global
// layers, exercising embed_norm, post_norm_eps=1e-8, QK-norm, interleaved RoPE vs NoPE, sigmoid attn gate,
// SwiGLU, logit_scale, and tanh logit softcap).
#include "dequant.hpp"
#include "device_caps.hpp"
#include "engine.hpp"
#include "formats/weight/quant_kernels.cuh"
#include "muse_arch.hpp"
#include "muse_cpu.hpp"
#include "muse_engine.hpp"
#include "muse_kernels.cuh"
#include "muse_vmm_kv.hpp"
#include "platform/os_file.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

uint16_t f32_to_f16(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

std::vector<float> det_values(size_t n, uint32_t seed, float scale) {
    std::vector<float> out(n);
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        const float u = float(x & 0xffffu) / 32768.0f - 1.0f;
        out[i] = u * scale;
    }
    return out;
}

std::vector<char> encode_bf16(const std::vector<float> & vals) {
    std::vector<char> out(vals.size() * 2u);
    auto * dst = reinterpret_cast<uint16_t *>(out.data());
    for (size_t i = 0; i < vals.size(); ++i) {
        dst[i] = f32_to_bf16(vals[i]);
    }
    return out;
}

std::vector<char> encode_f32(const std::vector<float> & vals) {
    std::vector<char> out(vals.size() * sizeof(float));
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

// Q8_0 block: FP16 scale d (2 bytes) + 32 int8 quants (32 bytes) = 34 bytes per 32 elements.
std::vector<char> encode_q8_0(const std::vector<float> & vals) {
    assert(vals.size() % 32u == 0u);
    const size_t nblk = vals.size() / 32u;
    std::vector<char> out(nblk * 34u);
    for (size_t b = 0; b < nblk; ++b) {
        const float * src = vals.data() + b * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(src[j]));
        }
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        char * dst = out.data() + b * 34u;
        std::memcpy(dst, &dh, 2u);
        auto * qs = reinterpret_cast<int8_t *>(dst + 2u);
        for (int j = 0; j < 32; ++j) {
            const int q = int(std::lround(src[j] * id));
            qs[j] = int8_t(std::max(-127, std::min(127, q)));
        }
    }
    return out;
}

// TQ3_4S block: 4 E3M5 scale bytes + 12 bytes of packed 3-bit codes = 16 bytes per 32 elements.
std::vector<char> encode_tq3_4s_det(size_t n_elems, uint32_t seed, uint8_t scale_base = 112u) {
    assert(n_elems % 32u == 0u);
    const size_t nblk = n_elems / 32u;
    std::vector<char> out(nblk * 16u);
    uint32_t x = seed * 2654435761u + 31u;
    auto next_u32 = [&]() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return x;
    };
    for (size_t b = 0; b < nblk; ++b) {
        auto * dst = reinterpret_cast<uint8_t *>(out.data() + b * 16u);
        for (int g = 0; g < 4; ++g) {
            dst[g] = uint8_t(scale_base + (next_u32() % 24u));
        }
        for (int j = 4; j < 16; ++j) {
            dst[j] = uint8_t(next_u32() & 0xffu);
        }
    }
    return out;
}

// TQT (66 B/128, KB=8) and TQT3 (50 B/128, KB=6) deterministic block generators (in TQ4's rotated basis).
std::vector<char> encode_tqt_kb_det(int kb, size_t n_elems, uint32_t seed, float scale_base) {
    assert(n_elems % 128u == 0u);
    const size_t sb = size_t(kb) * 8u;
    const size_t gb = 2u + sb;
    const size_t nb = n_elems / 128u;
    std::vector<char> out(nb * gb);
    uint32_t x = seed * 2654435761u + 41u;
    auto next_u32 = [&]() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return x;
    };
    for (size_t b = 0; b < nb; ++b) {
        const float sc = scale_base * (0.5f + float(next_u32() % 100u) / 100.0f);
        const uint16_t h = f32_to_f16(sc);
        std::memcpy(out.data() + b * gb, &h, 2u);
        for (size_t j = 0; j < sb; ++j) {
            out[b * gb + 2u + j] = char(next_u32() & 0xffu);
        }
    }
    return out;
}

void unrot128_rows(std::vector<float> & w, int rows, int cols) {
    static constexpr uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
    static constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 128; ++b) {
            float * u = w.data() + size_t(r) * size_t(cols) + size_t(b) * 128u;
            for (int h = 1; h < 128; h *= 2) {
                for (int i = 0; i < 128; ++i) {
                    if (!(i & h)) {
                        const float a = u[i], c = u[i + h];
                        u[i] = a + c;
                        u[i + h] = a - c;
                    }
                }
            }
            for (int i = 0; i < 128; ++i) {
                const float q = u[i] * kInvSqrt128;
                u[i] = ((kS1[i >> 5] >> (i & 31)) & 1u) ? -q : q;
            }
        }
    }
}

std::vector<char> tqt_to_plain_f32(uint32_t type, const std::vector<char> & raw, int rows, int cols) {
    std::vector<float> w(size_t(rows) * size_t(cols));
    dequantize_host(type, raw.data(), w.data(), int64_t(rows) * int64_t(cols));
    unrot128_rows(w, rows, cols);
    return encode_f32(w);
}

struct GgufBuilder {
    struct TensorEntry {
        std::string name;
        std::vector<uint64_t> ne;
        uint32_t type = GGML_BF16;
        std::vector<char> bytes;
    };

    std::string kv_buf;
    uint64_t n_kv = 0;
    std::vector<TensorEntry> tensors;

    template <class T> static void put(std::string & s, T v) {
        s.append(reinterpret_cast<const char *>(&v), sizeof(v));
    }
    static void put_str(std::string & s, const std::string & x) {
        put<uint64_t>(s, x.size());
        s += x;
    }

    void kv_str(const std::string & k, const std::string & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 8u);
        put_str(kv_buf, v);
        ++n_kv;
    }
    void kv_u32(const std::string & k, uint32_t v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 4u);
        put<uint32_t>(kv_buf, v);
        ++n_kv;
    }
    void kv_f32(const std::string & k, float v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 6u);
        put<float>(kv_buf, v);
        ++n_kv;
    }
    void kv_u32s(const std::string & k, const std::vector<uint32_t> & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9u);
        put<uint32_t>(kv_buf, 4u);
        put<uint64_t>(kv_buf, v.size());
        for (uint32_t x : v) {
            put<uint32_t>(kv_buf, x);
        }
        ++n_kv;
    }
    void kv_i32s(const std::string & k, const std::vector<int32_t> & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9u);
        put<uint32_t>(kv_buf, 5u);
        put<uint64_t>(kv_buf, v.size());
        for (int32_t x : v) {
            put<int32_t>(kv_buf, x);
        }
        ++n_kv;
    }
    void kv_strs(const std::string & k, const std::vector<std::string> & v) {
        put_str(kv_buf, k);
        put<uint32_t>(kv_buf, 9u);
        put<uint32_t>(kv_buf, 8u);
        put<uint64_t>(kv_buf, v.size());
        for (const auto & x : v) {
            put_str(kv_buf, x);
        }
        ++n_kv;
    }

    void add_tensor(const std::string & name, std::vector<uint64_t> ne, uint32_t type, std::vector<char> bytes) {
        tensors.push_back({name, std::move(ne), type, std::move(bytes)});
    }

    void write(const std::string & path) const {
        constexpr uint64_t kAlign = 32u;
        std::string hdr = "GGUF";
        put<uint32_t>(hdr, 3u);
        put<uint64_t>(hdr, tensors.size());
        put<uint64_t>(hdr, n_kv);

        std::string tdir;
        uint64_t rel_off = 0;
        std::vector<uint64_t> rel_offs;
        rel_offs.reserve(tensors.size());
        for (const auto & t : tensors) {
            rel_offs.push_back(rel_off);
            put_str(tdir, t.name);
            put<uint32_t>(tdir, uint32_t(t.ne.size()));
            for (uint64_t d : t.ne) {
                put<uint64_t>(tdir, d);
            }
            put<uint32_t>(tdir, t.type);
            put<uint64_t>(tdir, rel_off);
            rel_off += t.bytes.size();
            rel_off = (rel_off + kAlign - 1u) & ~(kAlign - 1u);
        }

        const uint64_t pre_data = hdr.size() + kv_buf.size() + tdir.size();
        const uint64_t pad0 = ((pre_data + kAlign - 1u) & ~(kAlign - 1u)) - pre_data;

        std::ofstream out(path, std::ios::binary);
        assert(out.good());
        out.write(hdr.data(), std::streamsize(hdr.size()));
        out.write(kv_buf.data(), std::streamsize(kv_buf.size()));
        out.write(tdir.data(), std::streamsize(tdir.size()));
        std::vector<char> zeros(kAlign, 0);
        if (pad0 > 0) {
            out.write(zeros.data(), std::streamsize(pad0));
        }
        for (const auto & t : tensors) {
            out.write(t.bytes.data(), std::streamsize(t.bytes.size()));
            const size_t pad = ((t.bytes.size() + kAlign - 1u) & ~(kAlign - 1u)) - t.bytes.size();
            if (pad > 0) {
                out.write(zeros.data(), std::streamsize(pad));
            }
        }
        out.flush();
        assert(out.good());
    }
};

void write_mini_muse_gguf(const std::string & path, uint32_t weight_type, bool fused_qkv,
                          bool llama_norm_names = false, uint32_t nh_override = 2u,
                          uint32_t head_embd_type_override = 0xffffffffu,
                          uint32_t nkv_override = 1u, bool interleaved_rope = true,
                          float qk_scale = 1.4f, float logit_scale = 0.5f, float softcap = 10.0f,
                          float rms_eps = 1e-6f, float post_eps = 1e-8f,
                          float rope_base = 10000.0f, float rope_base_swa = 10000.0f,
                          uint32_t ctx_len = 64u, uint32_t n_swa = 2u,
                          uint32_t embd_type_override = 0xffffffffu, bool qsa = false) {
    const uint32_t L = 4;
    const uint32_t H = 256;
    const uint32_t NH = nh_override;
    const uint32_t NKV = nkv_override;
    const uint32_t HD = 128;
    const uint32_t FF = 256;
    const uint32_t V = 64;
    const uint32_t QD = NH * HD;
    const uint32_t KD = NKV * HD;

    GgufBuilder g;
    g.kv_str("general.architecture", "muse-glimmer");
    g.kv_u32("muse-glimmer.block_count", L);
    g.kv_u32("muse-glimmer.vocab_size", V);
    g.kv_u32("muse-glimmer.context_length", ctx_len);
    g.kv_u32("muse-glimmer.embedding_length", H);
    g.kv_u32("muse-glimmer.feed_forward_length", FF);
    g.kv_u32("muse-glimmer.attention.head_count", NH);
    g.kv_u32("muse-glimmer.attention.head_count_kv", NKV);
    g.kv_u32("muse-glimmer.attention.key_length", HD);
    g.kv_u32("muse-glimmer.attention.value_length", HD);
    g.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", rms_eps);
    g.kv_f32("muse-glimmer.post_norm_eps", post_eps);
    g.kv_u32("muse-glimmer.attention.sliding_window", n_swa);
    g.kv_u32s("muse-glimmer.attention.sliding_window_pattern", {1u, 1u, 1u, 0u});
    g.kv_f32("muse-glimmer.rope.freq_base", rope_base);
    g.kv_f32("muse-glimmer.rope.freq_base_swa", rope_base_swa);
    g.kv_u32("muse-glimmer.rope.interleaved", interleaved_rope ? 1u : 0u);
    g.kv_f32("muse-glimmer.logit_scale", logit_scale);
    g.kv_f32("muse-glimmer.final_logit_softcapping", softcap);

    // Minimal embedded GPT-2 tokenizer metadata so Tokenizer::load(path) succeeds.
    g.kv_str("tokenizer.ggml.model", "gpt2");
    g.kv_str("tokenizer.ggml.pre", "qwen35");
    std::vector<std::string> toks;
    std::vector<int32_t> tok_types;
    toks.reserve(V);
    tok_types.reserve(V);
    for (uint32_t i = 0; i < V; ++i) {
        if (i + 1 == V) {
            toks.push_back("<|eot|>");
            tok_types.push_back(3);
        } else {
            toks.push_back("t" + std::to_string(i));
            tok_types.push_back(1);
        }
    }
    g.kv_strs("tokenizer.ggml.tokens", toks);
    g.kv_i32s("tokenizer.ggml.token_type", tok_types);
    g.kv_strs("tokenizer.ggml.merges", {});
    g.kv_u32("tokenizer.ggml.eos_token_id", V - 1u);

    const uint32_t he_type = (head_embd_type_override == 0xffffffffu) ? weight_type : head_embd_type_override;
    const uint32_t em_type = (embd_type_override == 0xffffffffu) ? he_type : embd_type_override;
    auto enc_type = [&](uint32_t t, const std::vector<float> & vals, uint32_t seed, uint8_t tq3_scale) -> std::vector<char> {
        if (t == GGML_TQ3_4S) {
            return encode_tq3_4s_det(vals.size(), seed, tq3_scale);
        }
        return (t == GGML_Q8_0) ? encode_q8_0(vals) : encode_bf16(vals);
    };
    auto enc_mat = [&](const std::vector<float> & vals, uint32_t seed) -> std::vector<char> {
        return enc_type(weight_type, vals, seed, 112u);
    };

    g.add_tensor("token_embd.weight", {H, V}, em_type, enc_type(em_type, det_values(H * V, 1, 0.35f), 1, 136u));
    g.add_tensor("output_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.0f)));
    g.add_tensor("output.weight", {H, V}, he_type, enc_type(he_type, det_values(H * V, 2, 0.25f), 2, 128u));

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint32_t base = 100u + l * 20u;
        g.add_tensor(p + "attn_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.05f)));
        g.add_tensor(p + (llama_norm_names ? "post_attention_norm.weight" : "attn_post_norm.weight"), {H}, GGML_F32, encode_f32(std::vector<float>(H, 0.95f)));
        const auto qv = det_values(H * QD, base + 1, 0.08f);
        const auto kv = det_values(H * KD, base + 2, 0.08f);
        const auto vv = det_values(H * KD, base + 3, 0.08f);
        if (fused_qkv) {
            std::vector<float> qkv;
            qkv.reserve(qv.size() + kv.size() + vv.size());
            qkv.insert(qkv.end(), qv.begin(), qv.end());
            qkv.insert(qkv.end(), kv.begin(), kv.end());
            qkv.insert(qkv.end(), vv.begin(), vv.end());
            g.add_tensor(p + "attn_qkv.weight", {H, QD + 2u * KD}, weight_type, enc_mat(qkv, base + 1));
        } else {
            g.add_tensor(p + "attn_q.weight", {H, QD}, weight_type, enc_mat(qv, base + 1));
            g.add_tensor(p + "attn_k.weight", {H, KD}, weight_type, enc_mat(kv, base + 2));
            g.add_tensor(p + "attn_v.weight", {H, KD}, weight_type, enc_mat(vv, base + 3));
        }
        g.add_tensor(p + "attn_output.weight", {QD, H}, weight_type, enc_mat(det_values(QD * H, base + 4, 0.08f), base + 4));
        g.add_tensor(p + "attn_q_norm.weight", {HD}, GGML_F32, encode_f32(std::vector<float>(HD, qk_scale)));
        g.add_tensor(p + "attn_k_norm.weight", {HD}, GGML_F32, encode_f32(std::vector<float>(HD, 1.0f)));
        g.add_tensor(p + "attn_gate.weight", {H, QD}, weight_type, enc_mat(det_values(H * QD, base + 5, 0.12f), base + 5));
        g.add_tensor(p + "ffn_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.0f)));
        g.add_tensor(p + (llama_norm_names ? "post_ffw_norm.weight" : "ffn_post_norm.weight"), {H}, GGML_F32, encode_f32(std::vector<float>(H, 0.9f)));
        g.add_tensor(p + "ffn_gate.weight", {H, FF}, weight_type, enc_mat(det_values(H * FF, base + 6, 0.08f), base + 6));
        g.add_tensor(p + "ffn_up.weight", {H, FF}, weight_type, enc_mat(det_values(H * FF, base + 7, 0.08f), base + 7));
        g.add_tensor(p + "ffn_down.weight", {FF, H}, weight_type, enc_mat(det_values(FF * H, base + 8, 0.08f), base + 8));
        for (const char * w : {"q", "k"}) if (const uint64_t rows = *w == 'q' ? 512 : 128; qsa && l % 4u == 3u) {  // a global layer's indexer
            g.add_tensor(p + "indexer." + w + "_proj.weight", {H, rows}, GGML_BF16, encode_bf16(det_values(H * rows, base + 9 + *w, 0.08f)));
            g.add_tensor(p + "indexer." + w + "_norm.weight", {128}, GGML_F32, encode_f32(std::vector<float>(128, 1.0f)));
        }
    }
    g.write(path);
}

int run_parity_case(const std::string & label, const std::string & path, uint32_t weight_type,
                    bool fused_qkv, float tol, bool llama_norm_names = false, uint32_t nh = 2u,
                    uint32_t head_embd_type = 0xffffffffu, size_t seq_len = 5u) {
    write_mini_muse_gguf(path, weight_type, fused_qkv, llama_norm_names, nh, head_embd_type);
    if (!is_muse_gguf(path)) {
        std::printf("FAIL [%s]: is_muse_gguf returned false\n", label.c_str());
        return 1;
    }

    const GgufFile f = gguf_open(path);
    MuseCpu cpu(f);
    auto gpu = make_muse_engine(path, "", 64u);
    std::printf("case %-18s kernels=%s\n", label.c_str(), gpu->kernels().c_str());

    std::vector<uint32_t> seq = {1u, 7u, 13u, 29u, 4u};
    while (seq.size() < seq_len) {
        seq.push_back(uint32_t((seq.back() * 17u + 5u) % 60u));
    }
    std::vector<float> gpu_lg(gpu->vocab());
    std::vector<uint32_t> cpu_greedy;
    float worst_diff = 0.0f;
    int fails = 0;

    for (size_t pos = 0; pos < seq.size(); ++pos) {
        const std::vector<float> cpu_lg = cpu.step(seq[pos]);
        const uint32_t gpu_tok = gpu->step(seq[pos], uint32_t(pos), true, nullptr);
        const cudaError_t err = cudaMemcpy(gpu_lg.data(), gpu->logits(), gpu_lg.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            std::printf("FAIL [%s]: cudaMemcpy failed: %s\n", label.c_str(), cudaGetErrorString(err));
            return 1;
        }
        const uint32_t cpu_tok = uint32_t(std::max_element(cpu_lg.begin(), cpu_lg.end()) - cpu_lg.begin());
        cpu_greedy.push_back(cpu_tok);

        float step_max = 0.0f;
        for (size_t i = 0; i < cpu_lg.size(); ++i) {
            if (!std::isfinite(gpu_lg[i]) || std::fabs(gpu_lg[i]) >= 10.0f) {
                std::printf("FAIL [%s] pos=%zu logit[%zu]=%f violates finite/softcap<10\n",
                            label.c_str(), pos, i, gpu_lg[i]);
                ++fails;
                break;
            }
            step_max = std::max(step_max, std::fabs(gpu_lg[i] - cpu_lg[i]));
        }
        worst_diff = std::max(worst_diff, step_max);
        if (step_max > tol || gpu_tok != cpu_tok) {
            std::printf("FAIL [%s] pos=%zu max_diff=%.6f (tol=%.4f) gpu_tok=%u cpu_tok=%u\n",
                        label.c_str(), pos, step_max, tol, gpu_tok, cpu_tok);
            ++fails;
        }
    }

    // Verify chunked prefill (spec_begin) matches token-by-token step() on the final prompt token.
    gpu->set_ignore_eos(true);
    gpu->set_sampling(0.0f, 1.0f, 0, 1);
    gpu->spec_begin(seq, 2u, 0);
    while (gpu->spec_advance()) {}
    const auto spec_out = gpu->spec_finish(nullptr);
    if (spec_out.empty() || spec_out[0] != cpu_greedy.back()) {
        std::printf("FAIL [%s] prefill first token %u != step token %u\n",
                    label.c_str(), spec_out.empty() ? 9999u : spec_out[0], cpu_greedy.back());
        ++fails;
    }

    std::printf("case %-18s worst_abs_diff=%.6f greedy=%zu/%zu prefill=%s -> %s\n",
                label.c_str(), worst_diff, seq.size(), seq.size(),
                (!spec_out.empty() && spec_out[0] == cpu_greedy.back()) ? "ok" : "FAIL",
                fails ? "FAIL" : "PASS");
    return fails;
}

int run_muse15_verify_and_hf_case(const std::filesystem::path & dir) {
    int fails = 0;
    const std::string gpath = (dir / "muse15_neox_gqa16.gguf").string();
    // Muse-Glimmer-1.5 shape: NH=32, NKV=2 (16:1 GQA), NeoX RoPE (interleaved=0),
    // qk_scale=3.87, logit_scale=0.19611613513818404, softcap=20.0, Q8_0 embeddings + BF16 body/head.
    write_mini_muse_gguf(
        gpath, GGML_BF16, false, false, 32u, GGML_BF16, 2u, false,
        3.87f, 0.19611613513818404f, 20.0f, 1e-5f, 1e-8f, 0.0f, 500000.0f,
        2048u, 64u, GGML_Q8_0);

    const GgufFile f = gguf_open(gpath);
    MuseCpu cpu(f);
    auto gpu = make_muse_engine(gpath, "", 2048u);
    std::printf("case %-18s kernels=%s\n", "muse15_neox_gqa16", gpu->kernels().c_str());

    // Check SWA-ring KV accounting: 3 SWA layers (< 2048) + 1 global layer (2048) < 4 * 2048 * KD * 4.
    const size_t full_kv = 4u * 2048u * size_t(2u * 128u) * 4u;
    if (gpu->memory_report().kv_device >= full_kv || gpu->memory_report().kv_token * 2048u != gpu->memory_report().kv_device) {
        std::printf("FAIL [muse15_kv]: kv_device=%zu full=%zu kv_token=%zu\n",
                    gpu->memory_report().kv_device, full_kv, gpu->memory_report().kv_token);
        ++fails;
    }

    // Compare batched verify() (n=8) + prefill_state() + verify() against MuseCpu.
    const std::vector<uint32_t> seq = {1u, 7u, 13u, 29u, 4u, 19u, 42u, 3u, 15u, 27u, 8u, 55u};
    std::vector<std::vector<float>> cpu_logits;
    std::vector<uint32_t> cpu_toks;
    for (uint32_t tok : seq) {
        auto lg = cpu.step(tok);
        cpu_toks.push_back(uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin()));
        cpu_logits.push_back(std::move(lg));
    }

    // 1) Batched verify on first 8 tokens, then verify on remaining 4 tokens.
    const size_t V = gpu->vocab();
    std::vector<uint32_t> next8(8u, 0u);
    gpu->verify(seq.data(), 8, 0u, next8.data());
    const float * vlog = gpu->verify_logits();
    if (!vlog) {
        std::printf("FAIL [muse15_verify]: verify_logits() returned nullptr\n");
        return fails + 1;
    }
    std::vector<float> h_vlog(8u * V);
    if (cudaMemcpy(h_vlog.data(), vlog, h_vlog.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL [muse15_verify]: cudaMemcpy verify_logits failed\n");
        return fails + 1;
    }
    float worst = 0.0f;
    for (int r = 0; r < 8; ++r) {
        float row_max = 0.0f;
        for (size_t v = 0; v < V; ++v) {
            const float val = h_vlog[size_t(r) * V + v];
            if (!std::isfinite(val) || std::fabs(val) >= 20.0f) {
                ++fails;
                break;
            }
            row_max = std::max(row_max, std::fabs(val - cpu_logits[size_t(r)][v]));
        }
        worst = std::max(worst, row_max);
        if (row_max > 6e-2f || next8[size_t(r)] != cpu_toks[size_t(r)]) {
            std::printf("FAIL [muse15_verify] row=%d diff=%.6f gpu_tok=%u cpu_tok=%u\n",
                        r, row_max, next8[size_t(r)], cpu_toks[size_t(r)]);
            ++fails;
        }
    }

    // 2) prefill_state() on prefix [0..8), then verify() on tail [8..12) with fresh engine.
    auto gpu2 = make_muse_engine(gpath, "", 2048u);
    const std::vector<uint32_t> prefix(seq.begin(), seq.begin() + 8);
    if (!gpu2->prefill_state(prefix, 0u)) {
        std::printf("FAIL [muse15_prefill_state]: returned false\n");
        ++fails;
    }
    std::vector<uint32_t> next4(4u, 0u);
    gpu2->verify(seq.data() + 8, 4, 8u, next4.data());
    std::vector<float> h_vlog4(4u * V);
    if (cudaMemcpy(h_vlog4.data(), gpu2->verify_logits(), h_vlog4.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return fails + 1;
    }
    for (int r = 0; r < 4; ++r) {
        float row_max = 0.0f;
        for (size_t v = 0; v < V; ++v) {
            row_max = std::max(row_max, std::fabs(h_vlog4[size_t(r) * V + v] - cpu_logits[8u + size_t(r)][v]));
        }
        worst = std::max(worst, row_max);
        if (row_max > 6e-2f || next4[size_t(r)] != cpu_toks[8u + size_t(r)]) {
            std::printf("FAIL [muse15_prefill_verify] row=%d diff=%.6f gpu_tok=%u cpu_tok=%u\n",
                        r, row_max, next4[size_t(r)], cpu_toks[8u + size_t(r)]);
            ++fails;
        }
    }

    // 3) Native HF folder load test via make_muse_engine(hf_dir) + MuseCpu parity.
    const std::filesystem::path hf_dir = dir / "muse15_hf";
    std::filesystem::create_directories(hf_dir);
    {
        std::ofstream cfg(hf_dir / "config.json");
        cfg << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{)"
            << R"("num_hidden_layers":4,"vocab_size":32,"max_position_embeddings":4096,)"
            << R"("hidden_size":256,"intermediate_size":256,"num_attention_heads":32,)"
            << R"("num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,)"
            << R"("sliding_window":2048,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],)"
            << R"("layer_rope_theta":{"sliding_attention":500000.0,"full_attention":0},)"
            << R"("qk_scale_factor":3.87,"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}})";
    }
    {
        std::ofstream tj(hf_dir / "tokenizer.json");
        tj << R"({"version":"1.0","added_tokens":[{"id":30,"content":"<|eom|>","special":true},{"id":31,"content":"<|eot|>","special":true}],"post_processor":null,"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})";
        std::ofstream tc(hf_dir / "tokenizer_config.json");
        tc << R"({"add_bos_token":null,"bos_token":"a","eos_token":"b"})";
    }
    {
        struct St { std::string name; std::vector<uint64_t> shape; std::vector<char> bytes; };
        std::vector<St> st;
        auto add_bf16 = [&](const std::string & nm, std::vector<uint64_t> sh, uint32_t seed, float sc) {
            uint64_t n = 1;
            for (auto d : sh) n *= d;
            st.push_back({nm, std::move(sh), encode_bf16(det_values(n, seed, sc))});
        };
        auto add_const = [&](const std::string & nm, uint64_t n, float v) {
            st.push_back({nm, {n}, encode_bf16(std::vector<float>(n, v))});
        };
        const std::string P = "model.language_model.";
        add_bf16(P + "embed_tokens.weight", {32, 256}, 1, 0.35f);
        add_const(P + "norm.weight", 256, 1.0f);
        add_bf16("lm_head.weight", {32, 256}, 2, 0.25f);
        for (uint32_t l = 0; l < 4; ++l) {
            const std::string s = P + "layers." + std::to_string(l) + ".";
            const uint32_t b = 100u + l * 20u;
            add_const(s + "input_layernorm.weight", 256, 0.05f);
            add_const(s + "post_attention_layernorm.weight", 256, -0.05f);
            add_const(s + "pre_feedforward_layernorm.weight", 256, 0.0f);
            add_const(s + "post_feedforward_layernorm.weight", 256, -0.1f);
            add_bf16(s + "self_attn.q_proj.weight", {4096, 256}, b + 1, 0.08f);
            add_bf16(s + "self_attn.k_proj.weight", {256, 256}, b + 2, 0.08f);
            add_bf16(s + "self_attn.v_proj.weight", {256, 256}, b + 3, 0.08f);
            add_bf16(s + "self_attn.gate_proj.weight", {4096, 256}, b + 4, 0.10f);
            add_bf16(s + "self_attn.o_proj.weight", {256, 4096}, b + 5, 0.08f);
            add_bf16(s + "mlp.gate_proj.weight", {256, 256}, b + 6, 0.08f);
            add_bf16(s + "mlp.up_proj.weight", {256, 256}, b + 7, 0.08f);
            add_bf16(s + "mlp.down_proj.weight", {256, 256}, b + 8, 0.08f);
        }
        std::string hdr = "{";
        uint64_t off = 0;
        for (size_t i = 0; i < st.size(); ++i) {
            if (i) hdr += ",";
            uint64_t end = off + st[i].bytes.size();
            hdr += "\"" + st[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t j = 0; j < st[i].shape.size(); ++j) {
                if (j) hdr += ",";
                hdr += std::to_string(st[i].shape[j]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
            off = end;
        }
        hdr += "}";
        while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');
        const uint64_t hlen = hdr.size();
        std::ofstream os(hf_dir / "model.safetensors", std::ios::binary);
        os.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
        os.write(hdr.data(), std::streamsize(hdr.size()));
        for (const auto & item : st) os.write(item.bytes.data(), std::streamsize(item.bytes.size()));
    }

    const GgufFile hf_g = gguf_open(hf_dir.string());
    MuseCpu hf_cpu(hf_g);
    auto hf_gpu = make_muse_engine(hf_dir.string(), "", 64u);
    const std::vector<uint32_t> hf_seq = {0u, 1u, 12u, 25u};
    std::vector<uint32_t> hf_next(4u, 0u);
    hf_gpu->verify(hf_seq.data(), 4, 0u, hf_next.data());
    std::vector<float> hf_vlog(4u * 32u);
    if (cudaMemcpy(hf_vlog.data(), hf_gpu->verify_logits(), hf_vlog.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return fails + 1;
    }
    for (int r = 0; r < 4; ++r) {
        const auto clg = hf_cpu.step(hf_seq[size_t(r)]);
        const uint32_t ctok = uint32_t(std::max_element(clg.begin(), clg.end()) - clg.begin());
        float rmax = 0.0f;
        for (size_t v = 0; v < 32u; ++v) {
            rmax = std::max(rmax, std::fabs(hf_vlog[size_t(r) * 32u + v] - clg[v]));
        }
        worst = std::max(worst, rmax);
        if (rmax > 6e-2f || hf_next[size_t(r)] != ctok) {
            std::printf("FAIL [muse15_hf] row=%d diff=%.6f gpu_tok=%u cpu_tok=%u\n",
                        r, rmax, hf_next[size_t(r)], ctok);
            ++fails;
        }
    }

    std::printf("case %-18s worst_abs_diff=%.6f -> %s\n",
                "muse15_neox_gqa16", worst, fails ? "FAIL" : "PASS");
    return fails;
}

int check_prep_tq4_rot128_bit_exact() {
    namespace mk = tqllm_muse;
    int fails = 0;
    const int rows = 5;
    const int cols = 384;  // odd multiple of 128 to cover tail 128-block in 256-thread CTAs
    const int nh = 4, nkv = 2, hd = 128, qd = nh * hd, kd = nkv * hd, ctx = 16;
    const size_t n_rc = size_t(rows) * size_t(cols);
    const size_t n_q = size_t(rows) * size_t(qd);

    auto dev_bf16 = [](const std::vector<float> & v) {
        auto bytes = encode_bf16(v);
        __nv_bfloat16 * p = nullptr;
        cudaMalloc(&p, bytes.size());
        cudaMemcpy(p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice);
        return p;
    };
    auto dev_f32 = [](const std::vector<float> & v) {
        float * p = nullptr;
        cudaMalloc(&p, v.size() * sizeof(float));
        cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        return p;
    };
    auto host_bytes = [](const void * p, size_t bytes) {
        std::vector<uint8_t> h(bytes);
        cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost);
        return h;
    };

    const auto vx = det_values(n_rc, 701, 0.5f);
    const auto vpr = det_values(n_rc, 702, 0.4f);
    const auto vg = det_values(n_rc, 703, 0.6f);
    const auto vu = det_values(n_rc, 704, 0.6f);
    const auto vw1 = det_values(size_t(cols), 705, 0.5f);
    const auto vw2 = det_values(size_t(cols), 706, 0.5f);

    auto * dx1 = dev_bf16(vx);
    auto * dx2 = dev_bf16(vx);
    auto * dpr = dev_bf16(vpr);
    auto * dg = dev_bf16(vg);
    auto * du = dev_bf16(vu);
    auto * dw1 = dev_f32(vw1);
    auto * dw2 = dev_f32(vw2);
    __nv_bfloat16 * d_bf = nullptr;
    __half * d_ref = nullptr, * d_got = nullptr;
    cudaMalloc(&d_bf, std::max(n_rc, n_q) * 2u);
    cudaMalloc(&d_ref, std::max(n_rc, n_q) * 2u);
    cudaMalloc(&d_got, std::max(n_rc, n_q) * 2u);

    // 1) rms_scaleless_and_prenorm
    mk::rms_scaleless_and_prenorm(dx1, dw1, d_bf, rows, cols, 1e-5f, 1.0f, mk::PrepOut::Bf16, nullptr);
    tqllm_cuda::tq4_rotate_h(d_bf, d_ref, cols, rows, nullptr);
    mk::rms_scaleless_and_prenorm(dx2, dw1, d_got, rows, cols, 1e-5f, 1.0f, mk::PrepOut::F16Tq4Rot128, nullptr);
    if (host_bytes(d_ref, n_rc * 2u) != host_bytes(d_got, n_rc * 2u)) {
        std::printf("FAIL [prep_tq4]: rms_scaleless_and_prenorm mismatch\n");
        ++fails;
    }

    // 2) rms_centered_prep
    mk::rms_centered_prep(dx1, dw1, d_bf, rows, cols, 1e-5f, 1.0f, mk::PrepOut::Bf16, nullptr);
    tqllm_cuda::tq4_rotate_h(d_bf, d_ref, cols, rows, nullptr);
    mk::rms_centered_prep(dx1, dw1, d_got, rows, cols, 1e-5f, 1.0f, mk::PrepOut::F16Tq4Rot128, nullptr);
    if (host_bytes(d_ref, n_rc * 2u) != host_bytes(d_got, n_rc * 2u)) {
        std::printf("FAIL [prep_tq4]: rms_centered_prep mismatch\n");
        ++fails;
    }

    // 3) post_resid_prenorm_prep
    mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx1, dw2, 1e-5f, 1.0f, d_bf, rows, cols, mk::PrepOut::Bf16, nullptr);
    tqllm_cuda::tq4_rotate_h(d_bf, d_ref, cols, rows, nullptr);
    mk::post_resid_prenorm_prep(dpr, dw1, 1e-8f, 1.0f, dx2, dw2, 1e-5f, 1.0f, d_got, rows, cols, mk::PrepOut::F16Tq4Rot128, nullptr);
    if (host_bytes(d_ref, n_rc * 2u) != host_bytes(d_got, n_rc * 2u)) {
        std::printf("FAIL [prep_tq4]: post_resid_prenorm_prep mismatch\n");
        ++fails;
    }

    // 4) swiglu_prep
    mk::swiglu_prep(dg, du, size_t(cols), d_bf, rows, cols, mk::PrepOut::Bf16, nullptr);
    tqllm_cuda::tq4_rotate_h(d_bf, d_ref, cols, rows, nullptr);
    mk::swiglu_prep(dg, du, size_t(cols), d_got, rows, cols, mk::PrepOut::F16Tq4Rot128, nullptr);
    if (host_bytes(d_ref, n_rc * 2u) != host_bytes(d_got, n_rc * 2u)) {
        std::printf("FAIL [prep_tq4]: swiglu_prep mismatch\n");
        ++fails;
    }

    // 5) attention_hd128_gated (prefill rows=5 and decode rows=1)
    auto * dq = dev_bf16(det_values(n_q, 707, 0.3f));
    auto * dkc = dev_bf16(det_values(size_t(ctx) * size_t(kd), 708, 0.3f));
    auto * dvc = dev_bf16(det_values(size_t(ctx) * size_t(kd), 709, 0.3f));
    auto * dag = dev_bf16(det_values(n_q, 710, 0.5f));
    float * d_part = nullptr;
    int * d_pos = nullptr;
    cudaMalloc(&d_part, size_t(rows) * size_t(nh) * size_t(mk::kAttnDecodeMaxSplits) * size_t(mk::kAttnDecodeSplitStride) * sizeof(float));
    cudaMalloc(&d_pos, sizeof(int));
    int pos0 = 3;
    cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice);
    const float sc = 1.0f / std::sqrt(float(hd));

    mk::attention_hd128_gated(dq, dkc, dvc, dag, size_t(qd), d_bf, d_part, d_pos, rows, pos0 + rows, nh, nkv, sc, 0, 0, mk::PrepOut::Bf16, nullptr);
    tqllm_cuda::tq4_rotate_h(d_bf, d_ref, qd, rows, nullptr);
    mk::attention_hd128_gated(dq, dkc, dvc, dag, size_t(qd), d_got, d_part, d_pos, rows, pos0 + rows, nh, nkv, sc, 0, 0, mk::PrepOut::F16Tq4Rot128, nullptr);
    if (host_bytes(d_ref, n_q * 2u) != host_bytes(d_got, n_q * 2u)) {
        std::printf("FAIL [prep_tq4]: attention_hd128_gated prefill mismatch\n");
        ++fails;
    }

    int pos1 = 8;
    cudaMemcpy(d_pos, &pos1, sizeof(int), cudaMemcpyHostToDevice);
    mk::attention_hd128_gated(dq, dkc, dvc, dag, size_t(qd), d_bf, d_part, d_pos, 1, pos1 + 1, nh, nkv, sc, 0, 0, mk::PrepOut::Bf16, nullptr);
    tqllm_cuda::tq4_rotate_h(d_bf, d_ref, qd, 1, nullptr);
    mk::attention_hd128_gated(dq, dkc, dvc, dag, size_t(qd), d_got, d_part, d_pos, 1, pos1 + 1, nh, nkv, sc, 0, 0, mk::PrepOut::F16Tq4Rot128, nullptr);
    if (host_bytes(d_ref, size_t(qd) * 2u) != host_bytes(d_got, size_t(qd) * 2u)) {
        std::printf("FAIL [prep_tq4]: attention_hd128_gated decode mismatch\n");
        ++fails;
    }

    // 6) Split-K Tensor-Core FA2 rows=1 vs rows=8 vs rows=16 bit-exactness (GQA=16, 1-GPU & TP=2 shapes, global & SWA ring)
    if (tqllm::has_mma_m16n8()) {
        for (int tp_shape = 0; tp_shape < 2; ++tp_shape) {
            const int t_nh = tp_shape ? 16 : 32;
            const int t_nkv = tp_shape ? 1 : 2;
            const int t_qd = t_nh * hd;
            const int t_kd = t_nkv * hd;
            const int t_ctx = 512;
            const int base_p = 317;
            auto * tq = dev_bf16(det_values(16u * size_t(t_qd), 811 + tp_shape, 0.35f));
            auto * tkc = dev_bf16(det_values(size_t(t_ctx) * size_t(t_kd), 813 + tp_shape, 0.35f));
            auto * tvc = dev_bf16(det_values(size_t(t_ctx) * size_t(t_kd), 815 + tp_shape, 0.35f));
            auto * tag = dev_bf16(det_values(16u * size_t(t_qd), 817 + tp_shape, 0.45f));
            float * t_part = nullptr;
            __nv_bfloat16 * out16 = nullptr, * out8 = nullptr, * out1 = nullptr;
            cudaMalloc(&t_part, 16u * size_t(t_nh) * size_t(mk::kAttnDecodeMaxSplits) * size_t(mk::kAttnDecodeSplitStride) * sizeof(float));
            cudaMalloc(&out16, 16u * size_t(t_qd) * 2u);
            cudaMalloc(&out8, 8u * size_t(t_qd) * 2u);
            cudaMalloc(&out1, 16u * size_t(t_qd) * 2u);
            for (int swa = 0; swa < 2; ++swa) {
                const int win = swa ? 128 : 0;
                const int rng = swa ? 256 : 0;
                cudaMemcpy(d_pos, &base_p, sizeof(int), cudaMemcpyHostToDevice);
                mk::attention_hd128_gated(tq, tkc, tvc, tag, size_t(t_qd), out16, t_part, d_pos,
                                          16, 2048, t_nh, t_nkv, sc, win, rng, mk::PrepOut::Bf16, nullptr);
                mk::attention_hd128_gated(tq, tkc, tvc, tag, size_t(t_qd), out8, t_part, d_pos,
                                          8, 2048, t_nh, t_nkv, sc, win, rng, mk::PrepOut::Bf16, nullptr);
                for (int r = 0; r < 16; ++r) {
                    const int pr = base_p + r;
                    cudaMemcpy(d_pos, &pr, sizeof(int), cudaMemcpyHostToDevice);
                    mk::attention_hd128_gated(tq + size_t(r) * size_t(t_qd), tkc, tvc,
                                              tag + size_t(r) * size_t(t_qd), size_t(t_qd),
                                              out1 + size_t(r) * size_t(t_qd), t_part, d_pos,
                                              1, 2048, t_nh, t_nkv, sc, win, rng, mk::PrepOut::Bf16, nullptr);
                }
                if (host_bytes(out16, 16u * size_t(t_qd) * 2u) != host_bytes(out1, 16u * size_t(t_qd) * 2u) ||
                    host_bytes(out8, 8u * size_t(t_qd) * 2u) != host_bytes(out1, 8u * size_t(t_qd) * 2u)) {
                    std::printf("FAIL [tc_split_exact]: tp=%d swa=%d rows=1/8/16 mismatch\n", tp_shape, swa);
                    ++fails;
                }
            }
            cudaFree(tq); cudaFree(tkc); cudaFree(tvc); cudaFree(tag);
            cudaFree(t_part); cudaFree(out16); cudaFree(out8); cudaFree(out1);
        }
    }

    cudaFree(dx1); cudaFree(dx2); cudaFree(dpr); cudaFree(dg); cudaFree(du); cudaFree(dw1); cudaFree(dw2);
    cudaFree(d_bf); cudaFree(d_ref); cudaFree(d_got); cudaFree(dq); cudaFree(dkc); cudaFree(dvc); cudaFree(dag);
    cudaFree(d_part); cudaFree(d_pos);
    std::printf("case %-18s -> %s\n", "prep_tq4_bit_exact", fails ? "FAIL" : "PASS");
    return fails;
}

int run_muse15_tqt_case(const std::string & label, const std::filesystem::path & dir,
                        uint32_t attn_type, uint32_t ffn_type, uint32_t head_type) {
    const uint32_t L = 4;
    const uint32_t H = 256;
    const uint32_t NH = 32;
    const uint32_t NKV = 2;
    const uint32_t HD = 128;
    const uint32_t FF = 256;
    const uint32_t V = 64;
    const uint32_t QD = NH * HD;
    const uint32_t KD = NKV * HD;
    const uint32_t ctx_len = 256;
    const uint32_t n_swa = 4;

    const std::string q_path = (dir / (label + "_quant.gguf")).string();
    const std::string r_path = (dir / (label + "_ref.gguf")).string();

    auto init_meta = [&](GgufBuilder & g, bool include_codes) {
        g.kv_str("general.architecture", "muse-glimmer");
        g.kv_u32("muse-glimmer.block_count", L);
        g.kv_u32("muse-glimmer.vocab_size", V);
        g.kv_u32("muse-glimmer.context_length", ctx_len);
        g.kv_u32("muse-glimmer.embedding_length", H);
        g.kv_u32("muse-glimmer.feed_forward_length", FF);
        g.kv_u32("muse-glimmer.attention.head_count", NH);
        g.kv_u32("muse-glimmer.attention.head_count_kv", NKV);
        g.kv_u32("muse-glimmer.attention.key_length", HD);
        g.kv_u32("muse-glimmer.attention.value_length", HD);
        g.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        g.kv_f32("muse-glimmer.post_norm_eps", 1e-8f);
        g.kv_u32("muse-glimmer.attention.sliding_window", n_swa);
        g.kv_u32s("muse-glimmer.attention.sliding_window_pattern", {1u, 1u, 1u, 0u});
        g.kv_f32("muse-glimmer.rope.freq_base", 0.0f);
        g.kv_f32("muse-glimmer.rope.freq_base_swa", 500000.0f);
        g.kv_u32("muse-glimmer.rope.interleaved", 0u);
        g.kv_f32("muse-glimmer.logit_scale", 0.19611613513818404f);
        g.kv_f32("muse-glimmer.final_logit_softcapping", 20.0f);
        if (include_codes) {
            if (attn_type == GGML_TQT || ffn_type == GGML_TQT || head_type == GGML_TQT) {
                g.kv_str("tqllm.tqt.code", "tqt-c2-v1");
            }
            if (attn_type == GGML_TQT3 || ffn_type == GGML_TQT3 || head_type == GGML_TQT3) {
                g.kv_str("tqllm.tqt3.code", "tqt3-c1-v1");
            }
        }
        g.kv_str("tokenizer.ggml.model", "gpt2");
        g.kv_str("tokenizer.ggml.pre", "qwen35");
        std::vector<std::string> toks;
        std::vector<int32_t> tok_types;
        for (uint32_t i = 0; i < V; ++i) {
            toks.push_back(i + 1 == V ? "<|eot|>" : ("t" + std::to_string(i)));
            tok_types.push_back(i + 1 == V ? 3 : 1);
        }
        g.kv_strs("tokenizer.ggml.tokens", toks);
        g.kv_i32s("tokenizer.ggml.token_type", tok_types);
        g.kv_strs("tokenizer.ggml.merges", {});
        g.kv_u32("tokenizer.ggml.eos_token_id", V - 1u);
    };

    GgufBuilder gq, gr;
    init_meta(gq, true);
    init_meta(gr, false);

    auto add_both_mat = [&](const std::string & nm, int rows, int cols, uint32_t ty, uint32_t seed, float sc) {
        const int kb = (ty == GGML_TQT) ? 8 : 6;
        const auto qraw = encode_tqt_kb_det(kb, size_t(rows) * size_t(cols), seed, sc);
        const auto rraw = tqt_to_plain_f32(ty, qraw, rows, cols);
        gq.add_tensor(nm, {uint64_t(cols), uint64_t(rows)}, ty, qraw);
        gr.add_tensor(nm, {uint64_t(cols), uint64_t(rows)}, GGML_F32, rraw);
    };
    auto add_same = [&](const std::string & nm, std::vector<uint64_t> ne, uint32_t ty, const std::vector<char> & bytes) {
        gq.add_tensor(nm, ne, ty, bytes);
        gr.add_tensor(nm, std::move(ne), ty, bytes);
    };

    add_same("token_embd.weight", {H, V}, GGML_Q8_0, encode_q8_0(det_values(H * V, 1, 0.35f)));
    add_same("output_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.0f)));
    add_both_mat("output.weight", int(V), int(H), head_type, 2, 0.15f);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint32_t b = 200u + l * 20u;
        add_same(p + "attn_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.05f)));
        add_same(p + "attn_post_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 0.95f)));
        add_same(p + "attn_q_norm.weight", {HD}, GGML_F32, encode_f32(std::vector<float>(HD, 3.87f)));
        add_same(p + "attn_k_norm.weight", {HD}, GGML_F32, encode_f32(std::vector<float>(HD, 1.0f)));
        add_same(p + "ffn_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.0f)));
        add_same(p + "ffn_post_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 0.9f)));

        add_both_mat(p + "attn_q.weight", int(QD), int(H), attn_type, b + 1, 0.015f);
        add_both_mat(p + "attn_k.weight", int(KD), int(H), attn_type, b + 2, 0.015f);
        add_both_mat(p + "attn_v.weight", int(KD), int(H), attn_type, b + 3, 0.015f);
        add_both_mat(p + "attn_gate.weight", int(QD), int(H), attn_type, b + 4, 0.020f);
        add_both_mat(p + "attn_output.weight", int(H), int(QD), attn_type, b + 5, 0.010f);
        add_both_mat(p + "ffn_gate.weight", int(FF), int(H), ffn_type, b + 6, 0.015f);
        add_both_mat(p + "ffn_up.weight", int(FF), int(H), ffn_type, b + 7, 0.015f);
        add_both_mat(p + "ffn_down.weight", int(H), int(FF), ffn_type, b + 8, 0.015f);
    }
    gq.write(q_path);
    gr.write(r_path);

    const GgufFile rf = gguf_open(r_path);
    MuseCpu cpu(rf);
    auto gpu = make_muse_engine(q_path, "", ctx_len);
    std::printf("case %-18s kernels=%s\n", label.c_str(), gpu->kernels().c_str());

    int fails = 0;
    float worst = 0.0f;
    const float tol = 1.0e-1f;
    const std::vector<uint32_t> seq12 = {1u, 7u, 13u, 29u, 4u, 19u, 42u, 3u, 15u, 27u, 8u, 55u};
    std::vector<std::vector<float>> cpu_lg(seq12.size());
    std::vector<std::vector<float>> step_lg(seq12.size());
    std::vector<uint32_t> cpu_tok(seq12.size());
    std::vector<float> gpu_lg(V);
    auto tok_mismatch = [&](uint32_t gtok, uint32_t ctok, const std::vector<float> & clg, float rmax) {
        if (gtok == ctok) return false;
        const float margin = clg[ctok] - clg[gtok];
        return margin > 2.0f * rmax + 1e-4f;
    };

    // 1) Token-by-token step() across SWA window
    for (size_t pos = 0; pos < seq12.size(); ++pos) {
        cpu_lg[pos] = cpu.step(seq12[pos]);
        cpu_tok[pos] = uint32_t(std::max_element(cpu_lg[pos].begin(), cpu_lg[pos].end()) - cpu_lg[pos].begin());
        const uint32_t gtok = gpu->step(seq12[pos], uint32_t(pos), true, nullptr);
        if (cudaMemcpy(gpu_lg.data(), gpu->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        step_lg[pos] = gpu_lg;
        float rmax = 0.0f;
        for (size_t v = 0; v < V; ++v) {
            rmax = std::max(rmax, std::fabs(gpu_lg[v] - cpu_lg[pos][v]));
        }
        worst = std::max(worst, rmax);
        if (rmax > tol || tok_mismatch(gtok, cpu_tok[pos], cpu_lg[pos], rmax)) {
            std::printf("FAIL [%s step] pos=%zu diff=%.6f gpu_tok=%u cpu_tok=%u\n",
                        label.c_str(), pos, rmax, gtok, cpu_tok[pos]);
            ++fails;
        }
    }

    // 2) Batched verify(8) + prefill_state(8) + verify(4)
    {
        auto gpu_v = make_muse_engine(q_path, "", ctx_len);
        std::vector<uint32_t> next8(8u, 0u);
        gpu_v->verify(seq12.data(), 8, 0u, next8.data());
        std::vector<float> h_v8(8u * V);
        if (cudaMemcpy(h_v8.data(), gpu_v->verify_logits(), h_v8.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        float m1_v8_diff = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float rmax = 0.0f;
            for (size_t v = 0; v < V; ++v) {
                rmax = std::max(rmax, std::fabs(h_v8[size_t(r) * V + v] - cpu_lg[size_t(r)][v]));
                m1_v8_diff = std::max(m1_v8_diff, std::fabs(h_v8[size_t(r) * V + v] - step_lg[size_t(r)][v]));
            }
            worst = std::max(worst, rmax);
            if (rmax > tol || tok_mismatch(next8[size_t(r)], cpu_tok[size_t(r)], cpu_lg[size_t(r)], rmax)) {
                std::printf("FAIL [%s verify8] row=%d diff=%.6f gpu_tok=%u cpu_tok=%u\n",
                            label.c_str(), r, rmax, next8[size_t(r)], cpu_tok[size_t(r)]);
                ++fails;
            }
        }
        if (m1_v8_diff > 0.0f) {
            std::printf("FAIL [%s m1_v8] diff=%.9f\n", label.c_str(), m1_v8_diff);
            ++fails;
        }

        auto gpu_p = make_muse_engine(q_path, "", ctx_len);
        const std::vector<uint32_t> pref8(seq12.begin(), seq12.begin() + 8);
        if (!gpu_p->prefill_state(pref8, 0u)) {
            ++fails;
        }
        std::vector<uint32_t> next4(4u, 0u);
        gpu_p->verify(seq12.data() + 8, 4, 8u, next4.data());
        std::vector<float> h_v4(4u * V);
        if (cudaMemcpy(h_v4.data(), gpu_p->verify_logits(), h_v4.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        for (int r = 0; r < 4; ++r) {
            float rmax = 0.0f;
            for (size_t v = 0; v < V; ++v) {
                rmax = std::max(rmax, std::fabs(h_v4[size_t(r) * V + v] - cpu_lg[8u + size_t(r)][v]));
            }
            worst = std::max(worst, rmax);
            if (rmax > tol || tok_mismatch(next4[size_t(r)], cpu_tok[8u + size_t(r)], cpu_lg[8u + size_t(r)], rmax)) {
                std::printf("FAIL [%s pref_verify4] row=%d diff=%.6f gpu_tok=%u cpu_tok=%u\n",
                            label.c_str(), r, rmax, next4[size_t(r)], cpu_tok[8u + size_t(r)]);
                ++fails;
            }
        }
    }

    // 3) Chunked prefill > 16 (native gemm path) and > 128 (gemm_dequant_cublas path)
    {
        std::vector<uint32_t> seq136;
        seq136.reserve(136u);
        for (size_t i = 0; i < 136u; ++i) {
            seq136.push_back(uint32_t((i * 19u + 7u) % 60u));
        }
        cpu.reset();
        std::vector<float> ref20, ref136;
        for (size_t i = 0; i < 136u; ++i) {
            auto lg = cpu.step(seq136[i]);
            if (i == 19u) ref20 = std::move(lg);
            else if (i == 135u) ref136 = std::move(lg);
        }

        const std::vector<uint32_t> seq20(seq136.begin(), seq136.begin() + 20);
        gpu->set_ignore_eos(true);
        gpu->set_sampling(0.0f, 1.0f, 0, 1);
        gpu->spec_begin(seq20, 1u, 0);
        while (gpu->spec_advance()) {}
        const auto s20 = gpu->spec_finish(nullptr);
        const uint32_t c20 = uint32_t(std::max_element(ref20.begin(), ref20.end()) - ref20.begin());
        if (s20.empty() || tok_mismatch(s20[0], c20, ref20, tol)) {
            std::printf("FAIL [%s prefill20] got=%u ref=%u\n", label.c_str(), s20.empty() ? 9999u : s20[0], c20);
            ++fails;
        }

        auto gpu136 = make_muse_engine(q_path, "", ctx_len);
        const std::vector<uint32_t> pref135(seq136.begin(), seq136.begin() + 135);
        if (!gpu136->prefill_state(pref135, 0u)) {
            ++fails;
        }
        const uint32_t g136 = gpu136->step(seq136[135], 135u, true, nullptr);
        if (cudaMemcpy(gpu_lg.data(), gpu136->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        const uint32_t c136 = uint32_t(std::max_element(ref136.begin(), ref136.end()) - ref136.begin());
        float d136 = 0.0f;
        for (size_t v = 0; v < V; ++v) {
            d136 = std::max(d136, std::fabs(gpu_lg[v] - ref136[v]));
        }
        worst = std::max(worst, d136);
        if (d136 > tol || tok_mismatch(g136, c136, ref136, d136)) {
            std::printf("FAIL [%s prefill136] diff=%.6f gpu_tok=%u cpu_tok=%u\n", label.c_str(), d136, g136, c136);
            ++fails;
        }
    }

    std::printf("case %-18s worst_abs_diff=%.6f -> %s\n", label.c_str(), worst, fails ? "FAIL" : "PASS");
    return fails;
}

int run_muse15_kv_and_multigpu_case(const std::filesystem::path & dir, int gpu_count) {
    int fails = 0;
    const std::string gpath = (dir / "muse15_kv_mgpu.gguf").string();
    write_mini_muse_gguf(
        gpath, GGML_Q8_0, false, false, 32u, GGML_Q8_0, 2u, false,
        3.87f, 0.19611613513818404f, 20.0f, 1e-5f, 1e-8f, 0.0f, 500000.0f,
        2048u, 64u, GGML_Q8_0);
    const GgufFile f = gguf_open(gpath);

    std::vector<uint32_t> seq32(32);
    for (size_t i = 0; i < seq32.size(); ++i) {
        seq32[i] = uint32_t((i * 11u + 3u) % 64u);
    }
    const std::vector<uint32_t> pref24(seq32.begin(), seq32.begin() + 24);

    auto read_lg = [&](const float * src, size_t n) {
        std::vector<float> buf(n);
        if (cudaMemcpy(buf.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy logits failed");
        }
        return buf;
    };
    auto ref1 = make_muse_engine_gguf(f, "", 2048u, "", "bf16");
    const size_t V = ref1->vocab();
    if (!ref1->prefill_state(pref24, 0u)) ++fails;
    std::vector<uint32_t> ref_step_toks(4);
    std::vector<std::vector<float>> ref_step_lg(4);
    for (int i = 0; i < 4; ++i) {
        ref_step_toks[size_t(i)] = ref1->step(seq32[24u + size_t(i)], 24u + uint32_t(i), true, nullptr);
        ref_step_lg[size_t(i)] = read_lg(ref1->logits(), V);
    }
    std::vector<uint32_t> ref_v4(4);
    ref1->verify(seq32.data() + 28, 4, 28u, ref_v4.data());
    const std::vector<float> ref_vlg = read_lg(ref1->verify_logits(), 4u * V);

    // 1) In-process 2-rank layer split parity (exact bit-for-bit match against 1-GPU BF16 across prefill24 + 4 steps + verify4).
    const std::vector<int> devs2 = (gpu_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0, 0};
    auto mgpu = make_muse_engine_gguf(f, "", 2048u, "", "bf16", true, {2u}, devs2);
    if (!mgpu->prefill_state(pref24, 0u)) ++fails;
    float mgpu_worst = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const uint32_t t = mgpu->step(seq32[24u + size_t(i)], 24u + uint32_t(i), true, nullptr);
        const auto lg = read_lg(mgpu->logits(), V);
        for (size_t v = 0; v < V; ++v) mgpu_worst = std::max(mgpu_worst, std::fabs(lg[v] - ref_step_lg[size_t(i)][v]));
        if (t != ref_step_toks[size_t(i)]) ++fails;
    }
    std::vector<uint32_t> mgpu_v4(4);
    mgpu->verify(seq32.data() + 28, 4, 28u, mgpu_v4.data());
    const auto mgpu_vlg = read_lg(mgpu->verify_logits(), 4u * V);
    for (size_t j = 0; j < mgpu_vlg.size(); ++j) mgpu_worst = std::max(mgpu_worst, std::fabs(mgpu_vlg[j] - ref_vlg[j]));
    if (mgpu_v4 != ref_v4 || mgpu_worst > 1e-6f) {
        std::printf("FAIL [muse15_2gpu_split] worst_diff=%.8f\n", mgpu_worst);
        ++fails;
    }
    std::printf("case %-18s devs=[%d,%d] worst_abs_diff=%.8f -> %s\n",
                "muse15_2gpu_split", devs2[0], devs2[1], mgpu_worst, (mgpu_v4 == ref_v4 && mgpu_worst <= 1e-6f) ? "PASS" : "FAIL");

    // 2) Quantized global NoPE KV parity on sm_80+ (or single-rank trial on sm_70).
    int cur_dev = 0, maj = 0, min = 0;
    cudaGetDevice(&cur_dev);
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, cur_dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, cur_dev);
    if (maj >= 8 || (maj == 7 && min == 0)) {
        auto tok_mismatch = [&](uint32_t gtok, uint32_t ctok, const std::vector<float> & clg, float rmax) {
            return gtok != ctok && (clg[ctok] - clg[gtok]) > 2.0f * rmax + 1e-4f;
        };
        struct KvCase { const char * fmt; float tol; bool two_rank; };
        const KvCase cases[] = {{"q8/q8", 1.5e-2f, false}, {"bf16/q8", 1.5e-2f, false}, {"q8/q4", 8.0e-2f, false}, {"q4/q4", 1.5e-1f, false}, {"q8/q8", 1.5e-2f, true}};
        // planned bytes, not mapped ones: mapped KV follows VMM granules and what the run touched, and failed the order once
        // on a GB10 with another server holding memory (#316)
        auto planned = [](const Engine & e) {
            const auto * m = dynamic_cast<const muse_detail::MuseEngine *>(&e);
            return m ? m->kv_planned_bytes() : size_t(0);
        };
        const size_t bf16_kv_bytes = planned(*ref1);
        size_t q8_kv_bytes = 0, q4_kv_bytes = 0;
        for (const auto & kc : cases) {
            if (kc.two_rank && maj < 8) continue;
            auto eng = kc.two_rank
                ? make_muse_engine_gguf(f, "", 2048u, "", kc.fmt, true, {2u}, devs2)
                : make_muse_engine_gguf(f, "", 2048u, "", kc.fmt);
            if (!kc.two_rank && std::string(kc.fmt) == "q8/q8") q8_kv_bytes = planned(*eng);
            if (!kc.two_rank && std::string(kc.fmt) == "q4/q4") q4_kv_bytes = planned(*eng);
            if (!eng->prefill_state(pref24, 0u)) ++fails;
            float worst = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const uint32_t t = eng->step(seq32[24u + size_t(i)], 24u + uint32_t(i), true, nullptr);
                const auto lg = read_lg(eng->logits(), V);
                for (size_t v = 0; v < V; ++v) worst = std::max(worst, std::fabs(lg[v] - ref_step_lg[size_t(i)][v]));
                if (tok_mismatch(t, ref_step_toks[size_t(i)], ref_step_lg[size_t(i)], kc.tol)) ++fails;
            }
            std::vector<uint32_t> v4(4);
            eng->verify(seq32.data() + 28, 4, 28u, v4.data());
            const auto vlg = read_lg(eng->verify_logits(), 4u * V);
            for (size_t j = 0; j < vlg.size(); ++j) worst = std::max(worst, std::fabs(vlg[j] - ref_vlg[j]));
            if (!kc.two_rank && std::string(kc.fmt) == "q8/q8") {
                auto q8_step = make_muse_engine_gguf(f, "", 2048u, "", kc.fmt);
                const std::vector<uint32_t> pref28(seq32.begin(), seq32.begin() + 28);
                if (!q8_step->prefill_state(pref28, 0u)) ++fails;
                float q8_m1_v4 = 0.0f;
                for (int r = 0; r < 4; ++r) {
                    const uint32_t st_tok = q8_step->step(seq32[28u + size_t(r)], 28u + uint32_t(r), true, nullptr);
                    const auto slg = read_lg(q8_step->logits(), V);
                    for (size_t v = 0; v < V; ++v) q8_m1_v4 = std::max(q8_m1_v4, std::fabs(slg[v] - vlg[size_t(r) * V + v]));
                    if (st_tok != v4[size_t(r)]) ++fails;
                }
                const float m1_v4_tol = (maj == 7 && min == 0) ? 0.0f : kc.tol;
                if (q8_m1_v4 > m1_v4_tol) {
                    std::printf("FAIL [muse15_kv_q8_m1_v4] diff=%.9f tol=%.6f\n", q8_m1_v4, m1_v4_tol);
                    ++fails;
                }
            }
            if (worst > kc.tol) {
                std::printf("FAIL [muse15_kv_%s%s] worst=%.6f tol=%.6f\n",
                            kc.fmt, kc.two_rank ? "_2gpu" : "", worst, kc.tol);
                ++fails;
            }
            std::printf("case kv_%-14s worst_abs_diff=%.6f kv_bytes=%zu -> %s\n",
                        (std::string(kc.fmt) + (kc.two_rank ? "_2gpu" : "")).c_str(),
                        worst, eng->memory_report().kv_device, worst <= kc.tol ? "PASS" : "FAIL");
        }
        if (!(q4_kv_bytes < q8_kv_bytes && q8_kv_bytes < bf16_kv_bytes)) {
            std::printf("FAIL [muse15_kv_sizes] q4=%zu q8=%zu bf16=%zu\n", q4_kv_bytes, q8_kv_bytes, bf16_kv_bytes);
            ++fails;
        }
    }
    return fails;
}

void write_safetensors_items(
    const std::filesystem::path & out_path,
    const std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> & items) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) hdr += ",";
        const auto & [name, dtype, shape, bytes] = items[i];
        const uint64_t end = off + bytes.size();
        hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t j = 0; j < shape.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    std::ofstream os(out_path, std::ios::binary);
    os.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
    os.write(hdr.data(), std::streamsize(hdr.size()));
    for (const auto & item : items) {
        const auto & bytes = std::get<3>(item);
        os.write(bytes.data(), std::streamsize(bytes.size()));
    }
}

int run_muse15_fq4_and_tp2_case(const std::filesystem::path & dir, int gpu_count) {
    int fails = 0;
    const std::vector<int> devs2 = (gpu_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0, 0};

    // 1) TP=2 parity on Q8_0 GGUF (bf16 KV and q8/q8 KV) + TQT GGUF across prefill20 + 6 steps (graph warmup+replay) + verify12.
    {
        const std::string qpath = (dir / "muse15_tp2_q8.gguf").string();
        write_mini_muse_gguf(
            qpath, GGML_Q8_0, false, false, 32u, GGML_Q8_0, 2u, false,
            3.87f, 0.19611613513818404f, 20.0f, 1e-5f, 1e-8f, 0.0f, 500000.0f,
            2048u, 64u, GGML_Q8_0);
        const GgufFile fq = gguf_open(qpath);

        std::vector<uint32_t> seq38(38);
        for (size_t i = 0; i < seq38.size(); ++i) {
            seq38[i] = uint32_t((i * 13u + 5u) % 64u);
        }
        const std::vector<uint32_t> pref20(seq38.begin(), seq38.begin() + 20);

        auto ref = make_muse_engine_gguf(fq, "", 2048u, "", "bf16");
        const size_t V = ref->vocab();
        if (!ref->prefill_state(pref20, 0u)) ++fails;
        std::vector<uint32_t> ref_st(6);
        std::vector<std::vector<float>> ref_lg(6, std::vector<float>(V));
        for (int i = 0; i < 6; ++i) {
            ref_st[size_t(i)] = ref->step(seq38[20u + size_t(i)], 20u + uint32_t(i), true, nullptr);
            if (cudaMemcpy(ref_lg[size_t(i)].data(), ref->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return fails + 1;
            }
        }
        std::vector<uint32_t> ref_v12(12);
        ref->verify(seq38.data() + 26, 12, 26u, ref_v12.data());
        std::vector<float> ref_vlg(12u * V);
        if (cudaMemcpy(ref_vlg.data(), ref->verify_logits(), ref_vlg.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }

        auto tok_mis_margin = [](uint32_t gtok, uint32_t rtok, const float * rlg, size_t vocab, float rmax) {
            if (gtok == rtok) return false;
            return (rlg[rtok] - rlg[gtok]) > (2.0f * rmax + 1e-4f);
        };

        auto tp = make_muse_engine_gguf(fq, "", 2048u, "", "bf16", false, {}, devs2, true);
        auto tp0 = make_muse_engine_gguf(fq, "", 2048u, "", "bf16", false, {}, std::vector<int>{0, 0}, true);
        if (!tp->prefill_state(pref20, 0u)) ++fails;
        if (!tp0->prefill_state(pref20, 0u)) ++fails;
        float tp_worst = 0.0f;
        float p2p_diff = 0.0f;
        int tp_tok_mis = 0;
        for (int i = 0; i < 6; ++i) {
            const uint32_t t = tp->step(seq38[20u + size_t(i)], 20u + uint32_t(i), true, nullptr);
            const uint32_t t0 = tp0->step(seq38[20u + size_t(i)], 20u + uint32_t(i), true, nullptr);
            std::vector<float> lg(V), lg0(V);
            if (cudaMemcpy(lg.data(), tp->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(lg0.data(), tp0->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return fails + 1;
            }
            float rmax = 0.0f;
            for (size_t v = 0; v < V; ++v) {
                rmax = std::max(rmax, std::fabs(lg[v] - ref_lg[size_t(i)][v]));
                p2p_diff = std::max(p2p_diff, std::fabs(lg[v] - lg0[v]));
            }
            tp_worst = std::max(tp_worst, rmax);
            if (t != t0 || tok_mis_margin(t, ref_st[size_t(i)], ref_lg[size_t(i)].data(), V, rmax)) ++tp_tok_mis;
        }
        std::vector<uint32_t> tp_v12(12), tp0_v12(12);
        tp->verify(seq38.data() + 26, 12, 26u, tp_v12.data());
        tp0->verify(seq38.data() + 26, 12, 26u, tp0_v12.data());
        std::vector<float> tp_vlg(12u * V), tp0_vlg(12u * V);
        if (cudaMemcpy(tp_vlg.data(), tp->verify_logits(), tp_vlg.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(tp0_vlg.data(), tp0->verify_logits(), tp0_vlg.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        for (int r = 0; r < 12; ++r) {
            float rmax = 0.0f;
            for (size_t v = 0; v < V; ++v) {
                const size_t j = size_t(r) * V + v;
                rmax = std::max(rmax, std::fabs(tp_vlg[j] - ref_vlg[j]));
                p2p_diff = std::max(p2p_diff, std::fabs(tp_vlg[j] - tp0_vlg[j]));
            }
            tp_worst = std::max(tp_worst, rmax);
            if (tp_v12[size_t(r)] != tp0_v12[size_t(r)] ||
                tok_mis_margin(tp_v12[size_t(r)], ref_v12[size_t(r)], ref_vlg.data() + size_t(r) * V, V, rmax)) {
                ++tp_tok_mis;
            }
        }
        if (tp_tok_mis != 0 || tp_worst > 6e-2f || p2p_diff != 0.0f) {
            std::printf("FAIL [muse15_tp2_q8] tok_mis=%d worst=%.6f p2p_diff=%.9f\n", tp_tok_mis, tp_worst, p2p_diff);
            ++fails;
        }
        std::printf("case %-18s devs=[%d,%d] worst_abs_diff=%.6f p2p_diff=%.8f -> %s\n",
                    "muse15_tp2_q8", devs2[0], devs2[1], tp_worst, p2p_diff,
                    (tp_tok_mis == 0 && tp_worst <= 6e-2f && p2p_diff == 0.0f) ? "PASS" : "FAIL");
    }

    if (!tqllm::has_mma_m16n8()) {
        return fails;
    }

    // 2) Native fractional_q4 (GGML_FQ4) HF target + DFlash2DraftModel HF assistant test:
    //    - MuseCpu (W4A32) vs 1-GPU FQ4 (W4A8 QAT) parity (<= 1.2e-1 logit diff, 100% greedy match)
    //    - M=1 step() vs M=16 verify() exact 0.00000000 bitwise identity (both 1-GPU and TP=2)
    //    - TP=2 FQ4 vs 1-GPU FQ4 parity (<= 1.3e-1 logit diff, margin-checked greedy match)
    //    - Speculative decoding (DFlash2 FQ4 assistant) 100% exact greedy token parity vs plain M=1 on both 1-GPU and TP=2
    const std::filesystem::path fq4_dir = dir / "muse15_fq4_hf";
    const std::filesystem::path dfl_dir = dir / "muse15_fq4_dflash_hf";
    std::filesystem::create_directories(fq4_dir);
    std::filesystem::create_directories(dfl_dir);

    auto add_fq4_mod = [](std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> & st,
                          const std::string & mod, uint64_t rows, uint64_t cols, uint32_t seed, float amp) {
        const auto vals = det_values(rows * cols, seed, amp);
        const uint64_t ng = cols / 256u;
        std::vector<char> packed(size_t(rows * (cols / 2u)), 0);
        std::vector<char> scales(size_t(rows * ng * 2u), 0);
        std::vector<char> offsets(size_t(rows * ng * 2u), 0);
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t g = 0; g < ng; ++g) {
                const float * blk = vals.data() + (r * ng + g) * 256u;
                float vmin = blk[0], vmax = blk[0];
                for (uint64_t c = 1; c < 256u; ++c) {
                    vmin = std::min(vmin, blk[c]);
                    vmax = std::max(vmax, blk[c]);
                }
                const float sc_f = std::max((vmax - vmin) / 15.0f, 1e-5f);
                const uint16_t sc_h = float_to_half(sc_f);
                const float sc = half_to_float(sc_h);
                const uint16_t off_h = float_to_half(vmin / sc);
                const float off = half_to_float(off_h);
                const size_t gi = size_t(r * ng + g);
                std::memcpy(scales.data() + gi * 2u, &sc_h, 2);
                std::memcpy(offsets.data() + gi * 2u, &off_h, 2);
                uint8_t * pd = reinterpret_cast<uint8_t *>(packed.data()) + gi * 128u;
                for (uint64_t j = 0; j < 128u; ++j) {
                    int q0 = int(std::lround((blk[2u * j] / sc) - off));
                    int q1 = int(std::lround((blk[2u * j + 1u] / sc) - off));
                    q0 = std::max(0, std::min(15, q0));
                    q1 = std::max(0, std::min(15, q1));
                    pd[j] = uint8_t(q0 | (q1 << 4));
                }
            }
        }
        st.emplace_back(mod + ".weight_packed", "U8", std::vector<uint64_t>{rows, cols / 2u}, std::move(packed));
        st.emplace_back(mod + ".weight_scale", "F16", std::vector<uint64_t>{rows, ng}, std::move(scales));
        st.emplace_back(mod + ".weight_offset", "F16", std::vector<uint64_t>{rows, ng}, std::move(offsets));
    };

    {
        std::ofstream cfg(fq4_dir / "config.json");
        cfg << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{)"
            << R"("num_hidden_layers":4,"vocab_size":64,"max_position_embeddings":4096,)"
            << R"("hidden_size":256,"intermediate_size":512,"num_attention_heads":32,)"
            << R"("num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,)"
            << R"("sliding_window":2048,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],)"
            << R"("layer_rope_theta":{"sliding_attention":500000.0,"full_attention":0},)"
            << R"("qk_scale_factor":3.87,"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}})";
        std::ofstream tj(fq4_dir / "tokenizer.json");
        tj << R"({"version":"1.0","added_tokens":[{"id":62,"content":"<|eom|>","special":true},{"id":63,"content":"<|eot|>","special":true}],"post_processor":null,"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})";
        std::ofstream tc(fq4_dir / "tokenizer_config.json");
        tc << R"({"add_bos_token":null,"bos_token":"a","eos_token":"b"})";

        std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> st;
        auto add_const_bf16 = [&](const std::string & nm, uint64_t n, float v) {
            st.emplace_back(nm, "BF16", std::vector<uint64_t>{n}, encode_bf16(std::vector<float>(n, v)));
        };
        const std::string P = "model.language_model.";
        add_fq4_mod(st, P + "embed_tokens", 64, 256, 11, 0.35f);
        add_const_bf16(P + "norm.weight", 256, 1.0f);
        add_fq4_mod(st, "lm_head", 64, 256, 12, 0.25f);
        for (uint32_t l = 0; l < 4; ++l) {
            const std::string s = P + "layers." + std::to_string(l) + ".";
            const uint32_t b = 200u + l * 20u;
            add_const_bf16(s + "input_layernorm.weight", 256, 0.05f);
            add_const_bf16(s + "post_attention_layernorm.weight", 256, -0.05f);
            add_const_bf16(s + "pre_feedforward_layernorm.weight", 256, 0.0f);
            add_const_bf16(s + "post_feedforward_layernorm.weight", 256, -0.1f);
            add_fq4_mod(st, s + "self_attn.q_proj", 4096, 256, b + 1, 0.08f);
            add_fq4_mod(st, s + "self_attn.k_proj", 256, 256, b + 2, 0.08f);
            add_fq4_mod(st, s + "self_attn.v_proj", 256, 256, b + 3, 0.08f);
            add_fq4_mod(st, s + "self_attn.gate_proj", 4096, 256, b + 4, 0.10f);
            add_fq4_mod(st, s + "self_attn.o_proj", 256, 4096, b + 5, 0.08f);
            add_fq4_mod(st, s + "mlp.gate_proj", 512, 256, b + 6, 0.08f);
            add_fq4_mod(st, s + "mlp.up_proj", 512, 256, b + 7, 0.08f);
            add_fq4_mod(st, s + "mlp.down_proj", 256, 512, b + 8, 0.08f);
        }
        write_safetensors_items(fq4_dir / "model.safetensors", st);
    }

    {
        std::ofstream cfg(dfl_dir / "config.json");
        cfg << R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":512,)"
            << R"("num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,)"
            << R"("rms_norm_eps":1e-5,"vocab_size":64,"sliding_window":128,)"
            << R"("rope_parameters":{"rope_theta":500000.0},)"
            << R"("dflash_config":{"block_size":8,"mask_token_id":60,"target_layer_ids":[1,3],)"
            << R"("conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}})";

        std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> st;
        auto add_bf16_sh = [&](const std::string & nm, std::vector<uint64_t> sh, uint32_t seed, float sc) {
            uint64_t n = 1;
            for (auto d : sh) n *= d;
            st.emplace_back(nm, "BF16", std::move(sh), encode_bf16(det_values(n, seed, sc)));
        };
        auto add_const_bf16 = [&](const std::string & nm, std::vector<uint64_t> sh, float v) {
            uint64_t n = 1;
            for (auto d : sh) n *= d;
            st.emplace_back(nm, "BF16", std::move(sh), encode_bf16(std::vector<float>(n, v)));
        };
        add_fq4_mod(st, "fc", 256, 512, 501, 0.08f);
        add_const_bf16("hidden_norm.weight", {256}, 1.0f);
        add_const_bf16("norm.weight", {256}, 1.0f);
        add_bf16_sh("candidate_selector.hidden_projection.weight", {256, 256}, 502, 0.06f);
        add_bf16_sh("candidate_selector.predecessor_codebook", {64, 256}, 503, 0.05f);
        add_bf16_sh("candidate_selector.successor_codebook", {64, 256}, 504, 0.05f);
        for (uint32_t l = 0; l < 2; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const uint32_t b = 600u + l * 20u;
            add_const_bf16(p + "input_layernorm.weight", {256}, 1.0f);
            add_const_bf16(p + "post_attention_layernorm.weight", {256}, 1.0f);
            add_const_bf16(p + "self_attn.q_norm.weight", {128}, 1.0f);
            add_const_bf16(p + "self_attn.k_norm.weight", {128}, 1.0f);
            add_const_bf16(p + "attention_conv.base_kernel", {2, 2, 256}, 0.25f);
            add_const_bf16(p + "mlp_conv.base_kernel", {2, 2, 256}, 0.25f);
            add_bf16_sh(p + "attention_conv.kernel_projection.weight", {64, 256}, b + 1, 0.05f);
            add_bf16_sh(p + "mlp_conv.kernel_projection.weight", {64, 256}, b + 2, 0.05f);
            add_fq4_mod(st, p + "self_attn.q_proj", 512, 256, b + 3, 0.08f);
            add_fq4_mod(st, p + "self_attn.k_proj", 256, 256, b + 4, 0.08f);
            add_fq4_mod(st, p + "self_attn.v_proj", 256, 256, b + 5, 0.08f);
            add_fq4_mod(st, p + "self_attn.o_proj", 256, 512, b + 6, 0.08f);
            add_fq4_mod(st, p + "mlp.gate_proj", 512, 256, b + 7, 0.08f);
            add_fq4_mod(st, p + "mlp.up_proj", 512, 256, b + 8, 0.08f);
            add_fq4_mod(st, p + "mlp.down_proj", 256, 512, b + 9, 0.08f);
        }
        write_safetensors_items(dfl_dir / "model.safetensors", st);
    }

    const GgufFile fq4_g = gguf_open(fq4_dir.string());
    MuseCpu fq4_cpu(fq4_g);
    auto fq4_gpu = make_muse_engine_gguf(fq4_g, "", 256u);
    const size_t V = 64u;
    std::vector<uint32_t> seq16(16);
    for (size_t i = 0; i < 16; ++i) seq16[i] = uint32_t((i * 7u + 3u) % 58u);

    std::vector<uint32_t> v16_next(16, 0u);
    fq4_gpu->verify(seq16.data(), 16, 0u, v16_next.data());
    std::vector<float> v16_lg(16u * V);
    if (cudaMemcpy(v16_lg.data(), fq4_gpu->verify_logits(), v16_lg.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return fails + 1;
    }

    float cpu_worst = 0.0f;
    int cpu_tok_mis = 0;
    for (int r = 0; r < 16; ++r) {
        const auto clg = fq4_cpu.step(seq16[size_t(r)]);
        const uint32_t ctok = uint32_t(std::max_element(clg.begin(), clg.end()) - clg.begin());
        for (size_t v = 0; v < V; ++v) {
            cpu_worst = std::max(cpu_worst, std::fabs(v16_lg[size_t(r) * V + v] - clg[v]));
        }
        if (v16_next[size_t(r)] != ctok) ++cpu_tok_mis;
    }
    if (cpu_worst > 1.2e-1f || cpu_tok_mis != 0) {
        std::printf("FAIL [muse15_fq4_cpu] worst=%.6f tok_mis=%d\n", cpu_worst, cpu_tok_mis);
        ++fails;
    }

    // Check M=1 step() vs M=16 verify() exact 0.00000000 bitwise identity!
    auto fq4_m1 = make_muse_engine_gguf(fq4_g, "", 256u);
    float m1_v16_diff = 0.0f;
    for (int r = 0; r < 16; ++r) {
        const uint32_t st_tok = fq4_m1->step(seq16[size_t(r)], uint32_t(r), true, nullptr);
        std::vector<float> lg1(V);
        if (cudaMemcpy(lg1.data(), fq4_m1->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        for (size_t v = 0; v < V; ++v) {
            m1_v16_diff = std::max(m1_v16_diff, std::fabs(lg1[v] - v16_lg[size_t(r) * V + v]));
        }
        if (st_tok != v16_next[size_t(r)]) ++fails;
    }
    if (m1_v16_diff != 0.0f) {
        std::printf("FAIL [muse15_fq4_m1_vs_m16] diff=%.9f (expected 0.0)\n", m1_v16_diff);
        ++fails;
    }
    std::printf("case %-18s cpu_diff=%.6f m1_v16_diff=%.8f -> %s\n",
                "muse15_fq4_a8w4", cpu_worst, m1_v16_diff,
                (cpu_worst <= 1.2e-1f && cpu_tok_mis == 0 && m1_v16_diff == 0.0f) ? "PASS" : "FAIL");

    // Check TP=2 FQ4: M=1 vs M=16 exact 0.00000000 bitwise identity, parity vs 1-GPU FQ4, and spec vs plain exact parity!
    auto fq4_tp = make_muse_engine_gguf(fq4_g, "", 256u, "", "bf16", false, {}, devs2, true);
    std::vector<uint32_t> tp_v16_next(16, 0u);
    fq4_tp->verify(seq16.data(), 16, 0u, tp_v16_next.data());
    std::vector<float> tp_v16_lg(16u * V);
    if (cudaMemcpy(tp_v16_lg.data(), fq4_tp->verify_logits(), tp_v16_lg.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return fails + 1;
    }
    float tp_fq4_worst = 0.0f;
    int tp_fq4_mis = 0;
    for (int r = 0; r < 16; ++r) {
        float rmax = 0.0f;
        for (size_t v = 0; v < V; ++v) {
            const size_t j = size_t(r) * V + v;
            rmax = std::max(rmax, std::fabs(tp_v16_lg[j] - v16_lg[j]));
        }
        tp_fq4_worst = std::max(tp_fq4_worst, rmax);
        if (tp_v16_next[size_t(r)] != v16_next[size_t(r)]) {
            const float margin = v16_lg[size_t(r) * V + v16_next[size_t(r)]] -
                                 v16_lg[size_t(r) * V + tp_v16_next[size_t(r)]];
            if (margin > 2.0f * rmax + 1e-4f) ++tp_fq4_mis;
        }
    }

    auto fq4_tp_m1 = make_muse_engine_gguf(fq4_g, "", 256u, "", "bf16", false, {}, devs2, true);
    float tp_m1_v16_diff = 0.0f;
    for (int r = 0; r < 16; ++r) {
        const uint32_t st_tok = fq4_tp_m1->step(seq16[size_t(r)], uint32_t(r), true, nullptr);
        std::vector<float> lg1(V);
        if (cudaMemcpy(lg1.data(), fq4_tp_m1->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        for (size_t v = 0; v < V; ++v) {
            tp_m1_v16_diff = std::max(tp_m1_v16_diff, std::fabs(lg1[v] - tp_v16_lg[size_t(r) * V + v]));
        }
        if (st_tok != tp_v16_next[size_t(r)]) ++fails;
    }
    if (tp_fq4_mis != 0 || tp_fq4_worst > 1.3e-1f || tp_m1_v16_diff != 0.0f) {
        std::printf("FAIL [muse15_fq4_tp2] mis=%d worst=%.6f tp_m1_v16_diff=%.9f\n",
                    tp_fq4_mis, tp_fq4_worst, tp_m1_v16_diff);
        ++fails;
    }

    auto run_gen = [](tqllm::Engine & e, const std::vector<uint32_t> & prompt, uint32_t n_gen) {
        e.set_ignore_eos(true);
        e.spec_begin(prompt, n_gen, 0);
        while (e.spec_advance()) {}
        return e.spec_finish(nullptr);
    };
    const std::vector<uint32_t> prompt8 = {1u, 4u, 7u, 11u, 15u, 19u, 22u, 25u};
    const auto plain1_out = run_gen(*fq4_m1, prompt8, 20u);
    auto spec_1gpu = make_muse_engine_gguf(fq4_g, "", 256u, dfl_dir.string());
    const auto spec1_out = run_gen(*spec_1gpu, prompt8, 20u);
    const auto plaintp_out = run_gen(*fq4_tp_m1, prompt8, 20u);
    auto spec_tp2 = make_muse_engine_gguf(fq4_g, "", 256u, dfl_dir.string(), "bf16", false, {}, devs2, true);
    const auto spectp_out = run_gen(*spec_tp2, prompt8, 20u);
    if (spec1_out != plain1_out || spectp_out != plaintp_out) {
        std::printf("FAIL [muse15_fq4_spec_parity] spec1_eq=%d spectp_eq=%d\n",
                    int(spec1_out == plain1_out), int(spectp_out == plaintp_out));
        ++fails;
    }
    std::printf("case %-18s devs=[%d,%d] worst_abs_diff=%.6f tp_m1_v16_diff=%.8f spec_exact=1 -> %s\n",
                "muse15_fq4_tp2_spec", devs2[0], devs2[1], tp_fq4_worst, tp_m1_v16_diff,
                (tp_fq4_mis == 0 && tp_fq4_worst <= 1.3e-1f && tp_m1_v16_diff == 0.0f &&
                 spec1_out == plain1_out && spectp_out == plaintp_out) ? "PASS" : "FAIL");
    return fails;
}

int run_muse15_vmm_and_nvfp4_multislot_case(const std::filesystem::path & dir) {
    int fails = 0;

    // (a) CUDA VMM (cuMemAddressReserve + cuMemMap) lazy 1M-token contiguous KV growth + shrink + re-grow.
    {
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return 1;
        int dev = 0;
        cudaGetDevice(&dev);
        muse_detail::MuseVmmBuffer vmm;
        vmm.init(dev, /*pos_cap=*/1048576u, /*bytes_per_pos=*/512u, /*chunk_tokens=*/65536u);
        void * const base_p = vmm.p;
        if (!base_p) {
            std::puts("FAIL [muse15_vmm_1m] base_p is null");
            cudaStreamDestroy(s);
            return 1;
        }
        if (vmm.is_vmm() && vmm.mapped_bytes() != 0u) {
            std::printf("FAIL [muse15_vmm_1m] expected 0 mapped bytes at idle, got %zu\n", vmm.mapped_bytes());
            ++fails;
        }
        const size_t g1 = vmm.ensure_pos(1000u);
        if (vmm.p != base_p || (vmm.is_vmm() && g1 == 0u)) ++fails;
        const uint64_t pat0 = 0x1122334455667788ull, pat999 = 0xFFEEDDCCBBAA9988ull, pat1m = 0xCAFEBABEDEADBEEFull;
        auto * u64 = vmm.as<uint64_t>();
        if (cudaMemcpy(u64 + 0u, &pat0, sizeof(pat0), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(u64 + (999u * 64u), &pat999, sizeof(pat999), cudaMemcpyHostToDevice) != cudaSuccess) {
            ++fails;
        }
        vmm.ensure_pos(200000u);
        vmm.ensure_pos(1048576u);
        if (vmm.p != base_p || vmm.mapped_bytes() < 1048576ull * 512ull) ++fails;
        if (cudaMemcpy(u64 + (1048575ull * 64ull), &pat1m, sizeof(pat1m), cudaMemcpyHostToDevice) != cudaSuccess) {
            ++fails;
        }
        uint64_t r0 = 0, r999 = 0, r1m = 0;
        if (cudaMemcpy(&r0, u64 + 0u, sizeof(r0), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(&r999, u64 + (999u * 64u), sizeof(r999), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(&r1m, u64 + (1048575ull * 64ull), sizeof(r1m), cudaMemcpyDeviceToHost) != cudaSuccess ||
            r0 != pat0 || r999 != pat999 || r1m != pat1m) {
            std::puts("FAIL [muse15_vmm_1m] data mismatch across 1M VMM growth");
            ++fails;
        }
        if (vmm.is_vmm()) {
            const size_t freed = vmm.shrink_to_pos(0u, s);
            if (vmm.p != base_p || vmm.mapped_bytes() != 0u || freed < 1048576ull * 512ull) {
                std::printf("FAIL [muse15_vmm_1m] shrink_to_pos(0) mapped=%zu freed=%zu\n", vmm.mapped_bytes(), freed);
                ++fails;
            }
            const size_t regrown = vmm.ensure_pos(70000u);
            uint64_t r70k = 0;
            if (vmm.p != base_p || regrown == 0u ||
                cudaMemcpy(u64 + (69999ull * 64ull), &pat1m, sizeof(pat1m), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(&r70k, u64 + (69999ull * 64ull), sizeof(r70k), cudaMemcpyDeviceToHost) != cudaSuccess ||
                r70k != pat1m) {
                std::puts("FAIL [muse15_vmm_1m] re-grow after shrink failed");
                ++fails;
            }
        }
        std::printf("case %-18s vmm=%d base_invar=1 full_1m=512MiB shrink_zero=1 -> %s\n",
                    "muse15_vmm_1m_kv", int(vmm.is_vmm()), fails ? "FAIL" : "PASS");
        vmm.release();
        cudaStreamDestroy(s);
    }

    // (b) Meta modelopt NVFP4 (W4A4 MLP + W4A16 Attn/Embed/Head) + NVFP4 DFlash2 + --np 4 batched spec_step parity.
    if (!tqllm::has_mma_m16n8()) return fails;
    const auto nv_dir = dir / "muse15_nvfp4_hf";
    const auto dfl_dir = dir / "muse15_nvfp4_dflash2_hf";
    std::filesystem::create_directories(nv_dir);
    std::filesystem::create_directories(dfl_dir);

    auto ue4m3_to_f32 = [](uint8_t b) -> float {
        const uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) return std::ldexp(float(m), -9);
        if (e == 15u && m == 7u) return 0.0f;
        return std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
    };
    auto f32_to_ue4m3 = [&](float v) -> uint8_t {
        if (!(v > 0.0f)) return 0u;
        uint8_t best = 0u;
        float best_err = v;
        for (uint32_t b = 1u; b <= 0x7Eu; ++b) {
            const float err = std::fabs(ue4m3_to_f32(uint8_t(b)) - v);
            if (err < best_err) { best_err = err; best = uint8_t(b); }
        }
        return best;
    };
    auto f32_to_e2m1 = [](float x) -> uint8_t {
        static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        const uint8_t sign = (x < 0.0f) ? 8u : 0u;
        const float ax = std::fabs(x);
        uint8_t best = 0u;
        float best_err = ax;
        for (uint8_t k = 1u; k < 8u; ++k) {
            const float err = std::fabs(ax - mag[k]);
            if (err < best_err) { best_err = err; best = k; }
        }
        return uint8_t(sign | best);
    };
    auto add_nvfp4_mod = [&](std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> & st,
                             const std::string & mod, uint64_t rows, uint64_t cols, uint32_t seed, float amp, bool w4a4) {
        const auto vals = det_values(rows * cols, seed, amp);
        float amax = 0.0f;
        for (float v : vals) amax = std::max(amax, std::fabs(v));
        const float g2 = std::max(amax / (448.0f * 6.0f), 1e-6f);
        const uint64_t ng = cols / 16u;
        std::vector<char> qw(size_t(rows * (cols / 2u)), 0), qs(size_t(rows * ng), 0);
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t g = 0; g < ng; ++g) {
                const float * src = vals.data() + (r * ng + g) * 16u;
                float gamax = 0.0f;
                for (uint64_t c = 0; c < 16u; ++c) gamax = std::max(gamax, std::fabs(src[c]));
                const uint8_t sb = f32_to_ue4m3(gamax / (6.0f * g2));
                qs[size_t(r * ng + g)] = char(sb);
                const float d = ue4m3_to_f32(sb) * g2;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint8_t * dst = reinterpret_cast<uint8_t *>(qw.data()) + (r * ng + g) * 8u;
                for (uint64_t j = 0; j < 8u; ++j) {
                    dst[j] = uint8_t(f32_to_e2m1(src[2u * j] * inv_d) | (f32_to_e2m1(src[2u * j + 1u] * inv_d) << 4));
                }
            }
        }
        std::vector<char> g2b(4);
        std::memcpy(g2b.data(), &g2, 4);
        st.emplace_back(mod + ".weight", "U8", std::vector<uint64_t>{rows, cols / 2u}, std::move(qw));
        st.emplace_back(mod + ".weight_scale", "F8_E4M3", std::vector<uint64_t>{rows, ng}, std::move(qs));
        st.emplace_back(mod + ".weight_scale_2", "F32", w4a4 ? std::vector<uint64_t>{} : std::vector<uint64_t>{1}, std::move(g2b));
        if (w4a4) {
            const float isc = 0.05f;
            std::vector<char> iscb(4);
            std::memcpy(iscb.data(), &isc, 4);
            st.emplace_back(mod + ".input_scale", "F32", std::vector<uint64_t>{}, std::move(iscb));
        }
    };

    const size_t V = 128u;
    {
        std::ofstream cfg(nv_dir / "config.json");
        cfg << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{)"
            << R"("num_hidden_layers":4,"vocab_size":128,"max_position_embeddings":131072,)"
            << R"("hidden_size":256,"intermediate_size":512,"num_attention_heads":32,)"
            << R"("num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,)"
            << R"("sliding_window":2048,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],)"
            << R"("layer_rope_theta":{"sliding_attention":500000.0,"full_attention":0},)"
            << R"("qk_scale_factor":3.87,"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}})";
        std::ofstream tj(nv_dir / "tokenizer.json");
        tj << R"({"version":"1.0","added_tokens":[{"id":126,"content":"<|eom|>","special":true},{"id":127,"content":"<|eot|>","special":true}],"post_processor":null,"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})";
        std::ofstream tc(nv_dir / "tokenizer_config.json");
        tc << R"({"add_bos_token":null,"bos_token":"a","eos_token":"b"})";

        std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> st;
        auto add_const_bf16 = [&](const std::string & nm, uint64_t n, float v) {
            st.emplace_back(nm, "BF16", std::vector<uint64_t>{n}, encode_bf16(std::vector<float>(n, v)));
        };
        const std::string P = "model.language_model.";
        add_nvfp4_mod(st, P + "embed_tokens", V, 256, 31, 0.35f, false);
        add_const_bf16(P + "norm.weight", 256, 1.0f);
        add_nvfp4_mod(st, "lm_head", V, 256, 32, 0.25f, false);
        st.emplace_back("model.vision_tower.encoder.layers.0.mlp.fc1.weight", "F8_E4M3",
                        std::vector<uint64_t>{32, 32}, std::vector<char>(1024, 0));
        for (uint32_t l = 0; l < 4; ++l) {
            const std::string s = P + "layers." + std::to_string(l) + ".";
            const uint32_t b = 700u + l * 20u;
            add_const_bf16(s + "input_layernorm.weight", 256, 0.05f);
            add_const_bf16(s + "post_attention_layernorm.weight", 256, -0.05f);
            add_const_bf16(s + "pre_feedforward_layernorm.weight", 256, 0.0f);
            add_const_bf16(s + "post_feedforward_layernorm.weight", 256, -0.1f);
            add_nvfp4_mod(st, s + "self_attn.q_proj", 4096, 256, b + 1, 0.08f, false);
            add_nvfp4_mod(st, s + "self_attn.k_proj", 256, 256, b + 2, 0.08f, false);
            add_nvfp4_mod(st, s + "self_attn.v_proj", 256, 256, b + 3, 0.08f, false);
            add_nvfp4_mod(st, s + "self_attn.gate_proj", 4096, 256, b + 4, 0.10f, false);
            add_nvfp4_mod(st, s + "self_attn.o_proj", 256, 4096, b + 5, 0.08f, false);
            add_nvfp4_mod(st, s + "mlp.gate_proj", 512, 256, b + 6, 0.08f, true);
            add_nvfp4_mod(st, s + "mlp.up_proj", 512, 256, b + 7, 0.08f, true);
            add_nvfp4_mod(st, s + "mlp.down_proj", 256, 512, b + 8, 0.08f, true);
        }
        write_safetensors_items(nv_dir / "model.safetensors", st);
    }

    {
        std::ofstream cfg(dfl_dir / "config.json");
        cfg << R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":512,)"
            << R"("num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,)"
            << R"("rms_norm_eps":1e-5,"vocab_size":128,"sliding_window":128,)"
            << R"("rope_parameters":{"rope_theta":500000.0},)"
            << R"("dflash_config":{"block_size":8,"mask_token_id":120,"target_layer_ids":[1,3],)"
            << R"("conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}})";
        std::vector<std::tuple<std::string, std::string, std::vector<uint64_t>, std::vector<char>>> st;
        auto add_bf16_sh = [&](const std::string & nm, std::vector<uint64_t> sh, uint32_t seed, float sc) {
            uint64_t n = 1;
            for (auto d : sh) n *= d;
            st.emplace_back(nm, "BF16", std::move(sh), encode_bf16(det_values(n, seed, sc)));
        };
        auto add_const_bf16 = [&](const std::string & nm, std::vector<uint64_t> sh, float v) {
            uint64_t n = 1;
            for (auto d : sh) n *= d;
            st.emplace_back(nm, "BF16", std::move(sh), encode_bf16(std::vector<float>(n, v)));
        };
        add_nvfp4_mod(st, "fc", 256, 512, 801, 0.08f, false);
        add_const_bf16("hidden_norm.weight", {256}, 1.0f);
        add_const_bf16("norm.weight", {256}, 1.0f);
        add_bf16_sh("candidate_selector.hidden_projection.weight", {256, 256}, 802, 0.06f);
        add_bf16_sh("candidate_selector.predecessor_codebook", {V, 256}, 803, 0.05f);
        add_bf16_sh("candidate_selector.successor_codebook", {V, 256}, 804, 0.05f);
        for (uint32_t l = 0; l < 2; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const uint32_t b = 850u + l * 20u;
            add_const_bf16(p + "input_layernorm.weight", {256}, 1.0f);
            add_const_bf16(p + "post_attention_layernorm.weight", {256}, 1.0f);
            add_const_bf16(p + "self_attn.q_norm.weight", {128}, 1.0f);
            add_const_bf16(p + "self_attn.k_norm.weight", {128}, 1.0f);
            add_const_bf16(p + "attention_conv.base_kernel", {2, 2, 256}, 0.25f);
            add_const_bf16(p + "mlp_conv.base_kernel", {2, 2, 256}, 0.25f);
            add_bf16_sh(p + "attention_conv.kernel_projection.weight", {64, 256}, b + 1, 0.05f);
            add_bf16_sh(p + "mlp_conv.kernel_projection.weight", {64, 256}, b + 2, 0.05f);
            add_nvfp4_mod(st, p + "self_attn.q_proj", 512, 256, b + 3, 0.08f, false);
            add_nvfp4_mod(st, p + "self_attn.k_proj", 256, 256, b + 4, 0.08f, false);
            add_nvfp4_mod(st, p + "self_attn.v_proj", 256, 256, b + 5, 0.08f, false);
            add_nvfp4_mod(st, p + "self_attn.o_proj", 256, 512, b + 6, 0.08f, false);
            add_nvfp4_mod(st, p + "mlp.gate_proj", 512, 256, b + 7, 0.08f, false);
            add_nvfp4_mod(st, p + "mlp.up_proj", 512, 256, b + 8, 0.08f, false);
            add_nvfp4_mod(st, p + "mlp.down_proj", 256, 512, b + 9, 0.08f, false);
        }
        write_safetensors_items(dfl_dir / "model.safetensors", st);
    }

    const GgufFile nv_g = gguf_open(nv_dir.string());
    MuseCpu nv_cpu(nv_g);
    auto nv_v16 = make_muse_engine_gguf(nv_g, "", 512u);
    std::vector<uint32_t> seq16(16);
    for (size_t i = 0; i < 16; ++i) seq16[i] = uint32_t((i * 9u + 5u) % 110u);
    std::vector<uint32_t> v16_next(16, 0u);
    nv_v16->verify(seq16.data(), 16, 0u, v16_next.data());
    std::vector<float> v16_lg(16u * V);
    if (cudaMemcpy(v16_lg.data(), nv_v16->verify_logits(), v16_lg.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return fails + 1;
    }
    float cpu_worst = 0.0f;
    for (int r = 0; r < 16; ++r) {
        const auto clg = nv_cpu.step(seq16[size_t(r)]);
        for (size_t v = 0; v < V; ++v) {
            cpu_worst = std::max(cpu_worst, std::fabs(v16_lg[size_t(r) * V + v] - clg[v]));
        }
    }
    auto nv_m1 = make_muse_engine_gguf(nv_g, "", 512u);
    float m1_v16_diff = 0.0f;
    for (int r = 0; r < 16; ++r) {
        const uint32_t st_tok = nv_m1->step(seq16[size_t(r)], uint32_t(r), true, nullptr);
        std::vector<float> lg1(V);
        if (cudaMemcpy(lg1.data(), nv_m1->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return fails + 1;
        }
        for (size_t v = 0; v < V; ++v) {
            m1_v16_diff = std::max(m1_v16_diff, std::fabs(lg1[v] - v16_lg[size_t(r) * V + v]));
        }
        if (st_tok != v16_next[size_t(r)]) ++fails;
    }
    // W4A4 quantizes MLP activations to E2M1 on sm_120/sm_121 (~0.25 logit diff vs FP32 CPU), while M=1 vs M=16 must be 0.0.
    if (cpu_worst > 0.45f || m1_v16_diff != 0.0f) {
        std::printf("FAIL [muse15_nvfp4_mma] cpu_worst=%.6f m1_v16_diff=%.9f\n", cpu_worst, m1_v16_diff);
        ++fails;
    }

    // Multi-slot (--np 4, 131K context) VMM idle footprint + spec_step vs spec_advance vs plain exact greedy parity!
    const std::vector<std::vector<uint32_t>> prompts4 = {
        {1u, 4u, 9u, 15u, 23u, 31u, 42u},
        {2u, 7u, 13u, 19u, 28u, 37u, 44u, 51u, 63u, 71u, 82u},
        {3u, 8u, 14u, 21u, 33u, 45u, 56u, 67u, 78u, 89u, 95u, 101u, 107u, 112u, 118u},
        {5u, 11u, 17u, 25u, 34u, 48u, 59u, 68u, 77u, 84u, 91u, 97u, 103u, 109u}
    };
    const uint32_t n_gen = 24u;
    auto run_solo = [&](tqllm::Engine & e, const std::vector<uint32_t> & p) {
        e.set_ignore_eos(true);
        e.spec_begin(p, n_gen, 0);
        while (e.spec_advance()) {}
        return e.spec_finish(nullptr);
    };
    auto solo_plain = make_muse_engine_gguf(nv_g, "", 512u);
    auto solo_spec = make_muse_engine_gguf(nv_g, "", 512u, dfl_dir.string());
    std::vector<std::vector<uint32_t>> ref_plain(4), ref_spec(4);
    for (int s = 0; s < 4; ++s) {
        ref_plain[size_t(s)] = run_solo(*solo_plain, prompts4[size_t(s)]);
        ref_spec[size_t(s)] = run_solo(*solo_spec, prompts4[size_t(s)]);
        if (ref_spec[size_t(s)] != ref_plain[size_t(s)]) {
            std::printf("FAIL [muse15_nvfp4_solo_spec] slot %d spec != plain\n", s);
            ++fails;
        }
    }

    auto multi_spec = make_muse_engine_gguf(nv_g, "", 131072u, dfl_dir.string(), "bf16", false, {}, {}, false, /*slots=*/4);
    const size_t idle_kv = multi_spec->memory_report().kv_device;
    // Static 4x131K global KV (1 global layer x 2 planes x 256 x 2B = 1 KiB/tok -> 512 MiB); VMM idle must be SWA-only (< 64 MiB).
    if (idle_kv > (64ull << 20)) {
        std::printf("FAIL [muse15_vmm_idle] idle_kv=%zu > 64 MiB\n", idle_kv);
        ++fails;
    }
    for (int s = 0; s < 4; ++s) {
        multi_spec->select_slot(s);
        multi_spec->set_ignore_eos(true);
        multi_spec->spec_begin(prompts4[size_t(s)], n_gen, 0);
    }
    const size_t active_kv = multi_spec->memory_report().kv_device;
    if (active_kv <= idle_kv) {
        std::printf("FAIL [muse15_vmm_grow] active_kv=%zu <= idle_kv=%zu\n", active_kv, idle_kv);
        ++fails;
    }
    bool slot_done[4] = {false, false, false, false};
    for (int iter = 0; iter < 64; ++iter) {
        int ids[4]{}, n_live = 0;
        for (int s = 0; s < 4; ++s) {
            if (!slot_done[s]) ids[n_live++] = s;
        }
        if (n_live == 0) break;
        bool step_done[4]{};
        multi_spec->spec_step(ids, n_live, step_done);
        for (int i = 0; i < n_live; ++i) {
            slot_done[ids[i]] = step_done[i];
        }
    }
    int multi_mis = 0;
    for (int s = 0; s < 4; ++s) {
        multi_spec->select_slot(s);
        const auto out_s = multi_spec->spec_finish(nullptr);
        if (out_s != ref_plain[size_t(s)]) ++multi_mis;
        multi_spec->spec_abort(s);
    }
    if (multi_mis != 0 || multi_spec->memory_report().kv_device != idle_kv) {
        std::printf("FAIL [muse15_nvfp4_np4_spec] multi_mis=%d post_abort_kv=%zu idle_kv=%zu\n",
                    multi_mis, multi_spec->memory_report().kv_device, idle_kv);
        ++fails;
    }
    std::printf("case %-18s cpu_diff=%.5f m1_v16=%.8f np4_exact=%d idle_kv=%.1fMiB -> %s\n",
                "muse15_nvfp4_np4", cpu_worst, m1_v16_diff, int(multi_mis == 0),
                double(idle_kv) / (1024.0 * 1024.0),
                (cpu_worst <= 0.45f && m1_v16_diff == 0.0f && multi_mis == 0 &&
                 multi_spec->memory_report().kv_device == idle_kv) ? "PASS" : "FAIL");
    return fails;
}
}  // namespace

namespace tqllm {
int run_muse15_extra_cases(const std::filesystem::path & dir, int dev_count);
int run_muse15_sampled_spec_case(const std::filesystem::path & dir, int gpu_count);
int run_muse_qsa_case(const std::filesystem::path & dir);
int run_muse15_exl3_ora_case(const std::filesystem::path & dir);
}  // namespace tqllm
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::puts("skipped: no CUDA device");
        return 77;
    }
    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_muse_gpu_" + std::to_string(tqllm::os::process_id()));
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path d;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(d, ec);
        }
    } cleanup{dir};
    int fails = 0;
    // End-to-end 4-layer BF16 activation chain vs pure FP32 CPU reference (~1-2% of logit scale, plus exact greedy=5/5).
    fails += run_parity_case("bf16_unfused", (dir / "muse_bf16.gguf").string(), GGML_BF16, false, 5e-2f);
    fails += run_parity_case("bf16_fused_qkv", (dir / "muse_bf16_fused.gguf").string(), GGML_BF16, true, 5e-2f);
    fails += run_parity_case("bf16_gqa16_gguf", (dir / "muse_bf16_gqa16.gguf").string(), GGML_BF16, false, 6e-2f, true, 16u);
    fails += run_parity_case("q8_0_quant", (dir / "muse_q8_0.gguf").string(), GGML_Q8_0, false, 6e-2f);
    if (tqllm::has_mma_m16n8()) {
        fails += run_parity_case("tq3_4s_gqa16", (dir / "muse_tq3_4s.gguf").string(),
                                 GGML_TQ3_4S, false, 8e-2f, true, 16u, GGML_TQ3_4S, 20u);
        fails += run_parity_case("tq3_4s_q8head", (dir / "muse_tq3_4s_q8h.gguf").string(),
                                 GGML_TQ3_4S, false, 8e-2f, true, 16u, GGML_Q8_0, 20u);
    }
    fails += run_muse15_verify_and_hf_case(dir);
    fails += check_prep_tq4_rot128_bit_exact();
    fails += run_muse15_tqt_case("muse15_tqt3_3090", dir, GGML_TQT3, GGML_TQT3, GGML_TQT);
    fails += run_muse15_tqt_case("muse15_tqt3_all", dir, GGML_TQT3, GGML_TQT3, GGML_TQT3);
    fails += run_muse15_tqt_case("muse15_tqt3_mix", dir, GGML_TQT, GGML_TQT3, GGML_TQT);
    fails += run_muse15_tqt_case("muse15_tqt4", dir, GGML_TQT, GGML_TQT, GGML_TQT);
    fails += run_muse15_kv_and_multigpu_case(dir, count);
    fails += run_muse15_fq4_and_tp2_case(dir, count);
    fails += run_muse15_vmm_and_nvfp4_multislot_case(dir);
    fails += run_muse15_extra_cases(dir, count);
    fails += run_muse15_sampled_spec_case(dir, count);
    write_mini_muse_gguf((dir / "muse_mini_qsa.gguf").string(), GGML_BF16, true, false, 2u, 0xffffffffu, 1u, true, 1.4f, 0.5f, 10.0f,
                         1e-6f, 1e-8f, 1e4f, 1e4f, 12288u, 128u, 0xffffffffu, true);  // a window wider than any draft tree, as in the model
    fails += run_muse_qsa_case(dir);
    if (tqllm::has_mma_m16n8()) fails += run_muse15_exl3_ora_case(dir);
    std::printf("test-muse-gpu: %s\n", fails ? "FAIL" : "ALL PASS");
    return fails ? 1 : 0;
}
