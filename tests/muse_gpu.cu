// GPU parity test for Muse Glimmer: builds synthetic miniature Muse Glimmer GGUFs in a temp folder
// (BF16 unfused QKV, BF16 fused QKV, and Q8_0 quantized WeightFormat dispatch) and compares MuseEngine
// against the pure CPU FP32 reference MuseCpu across 5 steps (crossing SWA window n_swa=2 on 3 SWA + 1 global
// layers, exercising embed_norm, post_norm_eps=1e-8, QK-norm, interleaved RoPE vs NoPE, sigmoid attn gate,
// SwiGLU, logit_scale, and tanh logit softcap).
#include "device_caps.hpp"
#include "engine.hpp"
#include "muse_arch.hpp"
#include "muse_cpu.hpp"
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
                          uint32_t head_embd_type_override = 0xffffffffu) {
    const uint32_t L = 4;
    const uint32_t H = 256;
    const uint32_t NH = nh_override;
    const uint32_t NKV = 1;
    const uint32_t HD = 128;
    const uint32_t FF = 256;
    const uint32_t V = 64;
    const uint32_t QD = NH * HD;
    const uint32_t KD = NKV * HD;

    GgufBuilder g;
    g.kv_str("general.architecture", "muse-glimmer");
    g.kv_u32("muse-glimmer.block_count", L);
    g.kv_u32("muse-glimmer.vocab_size", V);
    g.kv_u32("muse-glimmer.context_length", 64u);
    g.kv_u32("muse-glimmer.embedding_length", H);
    g.kv_u32("muse-glimmer.feed_forward_length", FF);
    g.kv_u32("muse-glimmer.attention.head_count", NH);
    g.kv_u32("muse-glimmer.attention.head_count_kv", NKV);
    g.kv_u32("muse-glimmer.attention.key_length", HD);
    g.kv_u32("muse-glimmer.attention.value_length", HD);
    g.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-6f);
    g.kv_u32("muse-glimmer.attention.sliding_window", 2u);
    g.kv_u32s("muse-glimmer.attention.sliding_window_pattern", {1u, 1u, 1u, 0u});
    g.kv_f32("muse-glimmer.rope.freq_base", 10000.0f);
    g.kv_f32("muse-glimmer.rope.freq_base_swa", 10000.0f);
    g.kv_f32("muse-glimmer.logit_scale", 0.5f);
    g.kv_f32("muse-glimmer.final_logit_softcapping", 10.0f);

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
    auto enc_type = [&](uint32_t t, const std::vector<float> & vals, uint32_t seed, uint8_t tq3_scale) -> std::vector<char> {
        if (t == GGML_TQ3_4S) {
            return encode_tq3_4s_det(vals.size(), seed, tq3_scale);
        }
        return (t == GGML_Q8_0) ? encode_q8_0(vals) : encode_bf16(vals);
    };
    auto enc_mat = [&](const std::vector<float> & vals, uint32_t seed) -> std::vector<char> {
        return enc_type(weight_type, vals, seed, 112u);
    };

    g.add_tensor("token_embd.weight", {H, V}, he_type, enc_type(he_type, det_values(H * V, 1, 0.35f), 1, 136u));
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
        g.add_tensor(p + "attn_q_norm.weight", {HD}, GGML_F32, encode_f32(std::vector<float>(HD, 1.4f)));
        g.add_tensor(p + "attn_k_norm.weight", {HD}, GGML_F32, encode_f32(std::vector<float>(HD, 1.0f)));
        g.add_tensor(p + "attn_gate.weight", {H, QD}, weight_type, enc_mat(det_values(H * QD, base + 5, 0.12f), base + 5));
        g.add_tensor(p + "ffn_norm.weight", {H}, GGML_F32, encode_f32(std::vector<float>(H, 1.0f)));
        g.add_tensor(p + (llama_norm_names ? "post_ffw_norm.weight" : "ffn_post_norm.weight"), {H}, GGML_F32, encode_f32(std::vector<float>(H, 0.9f)));
        g.add_tensor(p + "ffn_gate.weight", {H, FF}, weight_type, enc_mat(det_values(H * FF, base + 6, 0.08f), base + 6));
        g.add_tensor(p + "ffn_up.weight", {H, FF}, weight_type, enc_mat(det_values(H * FF, base + 7, 0.08f), base + 7));
        g.add_tensor(p + "ffn_down.weight", {FF, H}, weight_type, enc_mat(det_values(FF * H, base + 8, 0.08f), base + 8));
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

}  // namespace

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

    std::printf("test-muse-gpu: %s\n", fails ? "FAIL" : "ALL PASS");
    return fails ? 1 : 0;
}
