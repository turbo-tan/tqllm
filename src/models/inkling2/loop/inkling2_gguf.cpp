// llama.cpp inkling2_loop GGUF -> the engine's inkling2-loop view (inkling2_gguf.hpp). Names and layouts follow llama.cpp
// b12816 (conversion/inkling2.py, src/models/inkling2.cpp) and the folder view (src/core/hf/arch_inkling2_loop.cpp).
#include "inkling2_gguf.hpp"

#include "dequant.hpp"
#include "gguf.hpp"
#include "parallel_blocks.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

const float kE2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

uint16_t bf16_rne(float x, bool * inexact = nullptr) {
    uint32_t u; std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);  // NaN stays NaN
    if (inexact && (u & 0xffffu)) *inexact = true;
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

const char * type_name(uint32_t t) {
    switch (t) {
        case GGML_F32: return "F32"; case GGML_F16: return "F16"; case GGML_BF16: return "BF16"; case GGML_Q8_0: return "Q8_0";
        case GGML_Q4_0: return "Q4_0"; case GGML_Q4_1: return "Q4_1"; case GGML_Q5_0: return "Q5_0"; case GGML_Q5_1: return "Q5_1";
        case GGML_Q2_K: return "Q2_K"; case GGML_Q3_K: return "Q3_K"; case GGML_Q4_K: return "Q4_K"; case GGML_Q5_K: return "Q5_K";
        case GGML_Q6_K: return "Q6_K"; case GGML_IQ2_XXS: return "IQ2_XXS"; case GGML_IQ2_XS: return "IQ2_XS"; case GGML_IQ3_XXS: return "IQ3_XXS";
        case GGML_IQ1_S: return "IQ1_S"; case GGML_IQ4_NL: return "IQ4_NL"; case GGML_IQ3_S: return "IQ3_S"; case GGML_IQ2_S: return "IQ2_S";
        case GGML_IQ4_XS: return "IQ4_XS"; case GGML_IQ1_M: return "IQ1_M"; case GGML_NVFP4: return "NVFP4"; case 39: return "MXFP4";
        default: return "type";
    }
}
std::string type_str(uint32_t t) { return std::string(type_name(t)) + " (" + std::to_string(t) + ")"; }

std::vector<char> read_bytes(const std::string & file, uint64_t off, uint64_t n) {
    std::ifstream in(file, std::ios::binary);
    std::vector<char> b(n);
    in.seekg(std::streamoff(off));
    in.read(b.data(), std::streamsize(n));
    if (!in) throw std::runtime_error("inkling2 GGUF: read failed at offset " + std::to_string(off) + " of " + file);
    return b;
}

uint64_t row_bytes(uint32_t type, uint64_t cols, const std::string & name) { return gguf_tensor_bytes(type, {cols}, name); }

// n values of a stored tensor's bytes as F32 (any type the host dequantiser knows)
void to_f32(uint32_t type, const char * src, float * dst, int64_t n, const std::string & name) {
    if (type == GGML_F32) { std::memcpy(dst, src, size_t(n) * 4); return; }
    try {
        dequantize_host(type, src, dst, n);
    } catch (const std::exception &) {
        throw std::runtime_error("inkling2 GGUF: " + name + " has type " + type_str(type) + ", which this loader cannot read");
    }
}

// E4M3 (positive, finite: codes 0 .. 126) nearest to x >= 0, ties to the even code
uint8_t e4m3_nearest(float x) {
    static const std::vector<float> v = [] { std::vector<float> t(127); for (int i = 0; i < 127; ++i) t[size_t(i)] = e4m3_to_float(uint8_t(i)); return t; }();
    if (!(x > 0.f)) return 0;
    if (x >= v[126]) return 126;
    const auto it = std::lower_bound(v.begin(), v.end(), x);
    const int hi = int(it - v.begin()), lo = hi - 1;
    if (lo < 0) return 0;
    const float dl = x - v[size_t(lo)], dh = v[size_t(hi)] - x;
    return uint8_t(dl < dh ? lo : dh < dl ? hi : (lo % 2 == 0 ? lo : hi));
}
// nearest E2M1 code (sign in bit 3) of x, ties to the even magnitude code
uint8_t e2m1_nearest(float x) {
    const float a = std::fabs(x);
    int best = 0; float bd = a;
    for (int i = 1; i < 8; ++i) {
        const float d = std::fabs(a - kE2M1[i]);
        if (d < bd || (d == bd && (i % 2 == 0) && (best % 2 == 1))) { bd = d; best = i; }
    }
    return uint8_t(best | (std::signbit(x) && best ? 8 : 0));
}

}  // namespace

void inkling2_nvfp4_row_to_nvfp4g(const uint8_t * src, float global, uint8_t * dst, size_t cols) {
    for (size_t k = 0; k < cols / 128; ++k) {
        uint8_t * rec = dst + k * 76;
        std::memcpy(rec, &global, 4);
        for (int h = 0; h < 2; ++h) {
            const uint8_t * blk = src + (2 * k + size_t(h)) * 36;
            for (int g = 0; g < 4; ++g) {
                const uint8_t e = blk[g] & 0x7F;
                rec[4 + 4 * h + g] = e == 0x7F ? 0 : e;
                const uint8_t * qs = blk + 4 + 8 * g;
                uint8_t * out = rec + 12 + (4 * h + g) * 8;
                for (int i = 0; i < 8; ++i) {  // values 2i, 2i + 1 of the group
                    auto nib = [&](int v) { return v < 8 ? qs[v] & 15 : qs[v - 8] >> 4; };
                    out[i] = uint8_t(nib(2 * i) | (nib(2 * i + 1) << 4));
                }
            }
        }
    }
}

void inkling2_f32_row_to_nvfp4g(const float * src, uint8_t * dst, size_t cols) {
    float amax = 0.f;
    for (size_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[c]));
    const float g = amax > 0.f ? amax / (6.0f * 448.0f) : 1.0f;
    for (size_t k = 0; k < cols / 128; ++k) {
        uint8_t * rec = dst + k * 76;
        std::memcpy(rec, &g, 4);
        for (int grp = 0; grp < 8; ++grp) {
            const float * x = src + k * 128 + size_t(grp) * 16;
            float a = 0.f;
            for (int i = 0; i < 16; ++i) a = std::max(a, std::fabs(x[i]));
            const int s0 = e4m3_nearest(a / (6.0f * g));
            int best = s0; double be = -1;
            uint8_t codes[16], bc[16];
            for (int s = std::max(0, s0 - 1); s <= std::min(126, s0 + 1); ++s) {
                const float d = e4m3_to_float(uint8_t(s)) * g;
                double err = 0;
                for (int i = 0; i < 16; ++i) {
                    codes[i] = d > 0.f ? e2m1_nearest(x[i] / d) : 0;
                    const float v = (codes[i] & 8 ? -1.f : 1.f) * kE2M1[codes[i] & 7] * d;
                    err += double(v - x[i]) * double(v - x[i]);
                }
                if (be < 0 || err < be) { be = err; best = s; std::memcpy(bc, codes, 16); }
            }
            rec[4 + grp] = uint8_t(best);
            for (int i = 0; i < 8; ++i) rec[12 + grp * 8 + i] = uint8_t(bc[2 * i] | (bc[2 * i + 1] << 4));
        }
    }
}

void inkling2_unflip_static_taps(const float * gguf_ck, float * static_kc, size_t channels, size_t taps) {
    for (size_t c = 0; c < channels; ++c)
        for (size_t j = 0; j < taps; ++j) static_kc[j * channels + c] = gguf_ck[c * taps + (taps - 1 - j)];
}

bool inkling2_gguf_is(const GgufFile & f) { return f.has("general.architecture") && f.str("general.architecture") == "inkling2_loop"; }

std::vector<std::string> inkling2_gguf_adapt(GgufFile & f, InklingExpertLayout layout) {
    if (!inkling2_gguf_is(f)) throw std::runtime_error("inkling2 GGUF: " + f.path + " is not an inkling2_loop GGUF");
    const std::string S = "inkling2_loop.", A = "inkling2-loop.";
    auto src_num = [&](const std::string & k) {
        const auto it = f.kv.find(S + k);
        if (it == f.kv.end()) throw std::runtime_error("inkling2 GGUF: missing key " + S + k);
        const GgufValue & v = it->second;
        if (v.arr.empty()) return v.num;
        for (double x : v.arr)
            if (x != v.arr.front()) throw std::runtime_error("inkling2 GGUF: " + S + k + " differs between layers (unsupported)");
        return v.arr.front();
    };
    if (f.has(S + "loop.varying") && f.num(S + "loop.varying") != 0) throw std::runtime_error("inkling2 GGUF: a varying loop (loop.varying) is not supported");
    const int L = int(src_num("block_count")), D = int(src_num("embedding_length")), I = int(src_num("expert_feed_forward_length"));
    const int E = int(src_num("expert_count")), core0 = int(src_num("loop.start")), core1 = int(src_num("loop.end"));
    const uint64_t V = uint64_t(src_num("vocab_size_unpadded"));
    std::map<std::string, GgufValue> kv;
    for (const auto & [k, v] : f.kv)
        if (k.compare(0, S.size(), S) != 0) kv[k] = v;
    kv["general.architecture"].str = "inkling2-loop";
    auto key = [&](const std::string & k, double v) { kv[A + k].num = v; };
    for (const char * k : {"block_count", "context_length", "embedding_length", "expert_feed_forward_length", "expert_count", "expert_used_count",
                           "expert_weights_scale", "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.sliding_window",
                           "attention.layer_norm_rms_epsilon", "attention.qk_clip", "attention.relative_length", "attention.relative_extent",
                           "attention.relative_clip", "attention.log_scale_floor", "attention.log_scale_alpha", "shortconv.l_cache", "attn_res.block_size",
                           "final_logit_softcapping", "loop.gate_rank", "vocab_size"})
        key(k, src_num(k));
    key("expert_gate_softcap", src_num("activation.situ_beta"));
    key("expert_up_softcap", src_num("activation.situ_linear_beta"));
    key("loop.core_start", core0);
    key("loop.core_end", core1);
    key("loop.num_passes", src_num("loop.count"));
    key("output_vocab_size", double(V));
    const auto pat = f.kv.find(S + "attention.sliding_window_pattern");
    if (pat == f.kv.end() || int(pat->second.arr.size()) != L) throw std::runtime_error("inkling2 GGUF: attention.sliding_window_pattern");
    std::string full;
    for (double x : pat->second.arr) full += x != 0 ? '0' : '1';
    kv[A + "attention.full_layers"].str = full;

    const std::string path = f.path;
    const auto & src = f.tensors;
    auto at = [&](const std::string & n) -> GgufTensor {
        const auto it = src.find(n);
        if (it == src.end()) throw std::runtime_error("inkling2 GGUF: missing tensor " + n);
        GgufTensor t = it->second;
        if (t.file.empty()) t.file = path;
        return t;
    };
    auto has = [&](const std::string & n) { return src.count(n) != 0; };
    std::vector<std::string> notes;
    std::map<std::string, int> dense_converted;  // stored type -> dense tensors converted
    auto read_f32 = [](const GgufTensor & t, const std::string & n) {
        const auto b = read_bytes(t.file, t.offset, t.bytes);
        uint64_t nel = 1;
        for (auto e : t.ne) nel *= e;
        std::vector<float> v(nel);
        to_f32(t.type, b.data(), v.data(), int64_t(nel), n);
        return v;
    };
    // a tensor built on read from F32 values (rows of `ne`), stored as F32 or BF16
    auto built = [&](std::vector<uint64_t> ne, uint32_t type, std::function<std::vector<float>()> values, const std::string & kind = std::string()) {
        GgufTensor t; t.type = type; t.ne = std::move(ne);
        uint64_t nel = 1;
        for (auto e : t.ne) nel *= e;
        t.bytes = nel * (type == GGML_F32 ? 4 : 2);
        t.make = [values, type, nel, kind] {
            const auto v = values();
            if (v.size() != nel) throw std::runtime_error("inkling2 GGUF: built tensor size");
            std::vector<char> out(nel * (type == GGML_F32 ? 4 : 2));
            if (type == GGML_F32) std::memcpy(out.data(), v.data(), out.size());
            else {
                bool inexact = false;
                for (size_t i = 0; i < nel; ++i) { const uint16_t h = bf16_rne(v[i], &inexact); std::memcpy(out.data() + 2 * i, &h, 2); }
                static std::atomic<int> told{0};  // a fine-tune stores its loop controls / router in F32: one line, not one per tensor
                if (inexact && !kind.empty() && told++ == 0)
                    std::fprintf(stderr, "inkling2: GGUF: %s (and any later F32 gate / router / loop control): F32 values rounded to BF16\n", kind.c_str());
            }
            return out;
        };
        return t;
    };
    // values the engine reads as BF16 (clips, gates, the router, loop controls): BF16 as stored, else rounded from F32
    auto as_bf16 = [&](const std::string & n) {
        GgufTensor t = at(n);
        if (t.type == GGML_BF16) return t;
        if (t.type != GGML_F32) ++dense_converted[type_name(t.type)];
        return built(t.ne, GGML_BF16, [t, n, read_f32] { return read_f32(t, n); }, n);
    };
    // a dense projection: BF16 / Q8_0 as stored (the engine reads Q8_0 into BF16), anything else dequantised to BF16
    auto dense = [&](const std::string & n, uint64_t rows_keep = 0) {
        GgufTensor t = at(n);
        if (t.ne.size() != 2) throw std::runtime_error("inkling2 GGUF: " + n + " is not a matrix");
        const uint64_t rb = row_bytes(t.type, t.ne[0], n);
        if (rows_keep) {
            if (t.ne[1] < rows_keep) throw std::runtime_error("inkling2 GGUF: " + n + " has fewer rows than the vocabulary");
            t.ne[1] = rows_keep; t.bytes = rows_keep * rb;
        }
        if (t.type == GGML_BF16 || t.type == GGML_Q8_0 || (layout == InklingExpertLayout::gguf_rows && t.type == GGML_F32)) {
            if (t.type == GGML_Q8_0) ++dense_converted["Q8_0"];
            return t;
        }
        ++dense_converted[type_name(t.type)];
        return built(t.ne, GGML_BF16, [t, n, read_f32] { return read_f32(t, n); });
    };
    // routed experts rows [row0, row0 + nrows) of every expert of a [cols][rows][E] stack
    auto experts = [&](const std::string & n, uint64_t row0, uint64_t nrows, const std::string & scale_name) {
        const GgufTensor w = at(n);
        if (w.ne.size() != 3 || w.ne[2] != uint64_t(E) || row0 + nrows > w.ne[1]) throw std::runtime_error("inkling2 GGUF: " + n + " shape " + gguf_shape_string(w));
        const uint64_t cols = w.ne[0], rb = row_bytes(w.type, cols, n), per = rb * w.ne[1];
        if (layout == InklingExpertLayout::gguf_rows && w.type != GGML_NVFP4 && w.type != GGML_Q8_0)
            throw std::runtime_error("inkling2 GGUF: unsupported native expert format " + type_str(w.type) + " in " + n);
        if (w.type == GGML_Q8_0 || layout == InklingExpertLayout::gguf_rows) {
            GgufTensor t; t.type = w.type; t.ne = {cols, nrows, w.ne[2]}; t.bytes = rb * nrows * w.ne[2]; t.file = w.file;
            for (uint64_t e = 0; e < w.ne[2]; ++e) {
                GgufTensor p; p.file = w.file; p.offset = w.offset + e * per + row0 * rb; p.bytes = rb * nrows;
                t.parts.push_back(p);
            }
            return t;
        }
        if (cols % 128) throw std::runtime_error("inkling2 GGUF: " + n + " has " + std::to_string(cols) + " columns (NVFP4G needs a multiple of 128)");
        const uint64_t ob = cols / 128 * 76;
        GgufTensor t; t.type = GGML_NVFP4G; t.ne = {cols, nrows, w.ne[2]}; t.bytes = ob * nrows * w.ne[2];
        std::shared_ptr<std::vector<float>> gl;
        if (w.type == GGML_NVFP4) {
            gl = std::make_shared<std::vector<float>>(size_t(E), 1.0f);
            if (has(scale_name)) {
                const GgufTensor s = at(scale_name);
                if (s.type != GGML_F32 || s.bytes != uint64_t(E) * 4) throw std::runtime_error("inkling2 GGUF: " + scale_name + " is not F32 [experts]");
                const auto b = read_bytes(s.file, s.offset, s.bytes);
                std::memcpy(gl->data(), b.data(), b.size());
            }
        } else {
            notes.push_back(n + ": " + type_name(w.type) + " requantised to NVFP4 at load (not id-exact against llama.cpp)");
        }
        const uint32_t type = w.type;
        t.make_slice = [w, row0, nrows, cols, rb, per, ob, gl, type, n](uint64_t e) {
            const auto b = read_bytes(w.file, w.offset + e * per + row0 * rb, rb * nrows);
            std::vector<char> out(ob * nrows);
            if (type == GGML_NVFP4) {
                for (uint64_t r = 0; r < nrows; ++r)
                    inkling2_nvfp4_row_to_nvfp4g(reinterpret_cast<const uint8_t *>(b.data()) + r * rb, (*gl)[size_t(e)],
                                                 reinterpret_cast<uint8_t *>(out.data()) + r * ob, size_t(cols));
            } else {
                std::vector<float> row(cols);
                for (uint64_t r = 0; r < nrows; ++r) {
                    to_f32(type, b.data() + r * rb, row.data(), int64_t(cols), n);
                    inkling2_f32_row_to_nvfp4g(row.data(), reinterpret_cast<uint8_t *>(out.data()) + r * ob, size_t(cols));
                }
            }
            return out;
        };
        t.make = [t, ob, nrows] {
            const uint64_t ne2 = t.ne[2], per_e = ob * nrows;
            std::vector<char> out(size_t(per_e * ne2));
            parallel_blocks(int64_t(ne2), [&](int64_t e) {
                const auto s = t.make_slice(uint64_t(e));
                std::memcpy(out.data() + size_t(e) * per_e, s.data(), s.size());
            }, 1);
            return out;
        };
        return t;
    };

    std::map<std::string, GgufTensor> T;
    T["token_embd.weight"] = dense("token_embd.weight");
    T["token_embd_norm.weight"] = at("token_embd_norm.weight");
    T["output_norm.weight"] = at("output_norm.weight");
    T["output.weight"] = dense(has("output.weight") ? "output.weight" : "token_embd.weight", V);
    T["output_res_q.weight"] = at("output_res_query.weight");
    {   // cross-pass message queries: blk.(core0 + j).loop_msg_query rows (q, k, v, ffn) -> the folder's q (q, ffn) / kv (k, v) stacks
        const int nc = core1 - core0;
        std::vector<GgufTensor> mq;
        for (int j = 0; j < nc; ++j) {
            mq.push_back(at("blk." + std::to_string(core0 + j) + ".loop_msg_query.weight"));
            if (mq.back().ne.size() != 2 || mq.back().ne[0] != uint64_t(D) || mq.back().ne[1] != 4)
                throw std::runtime_error("inkling2 GGUF: loop_msg_query shape " + gguf_shape_string(mq.back()));
        }
        auto stack = [mq, nc, D, read_f32](int a, int b) {
            std::vector<float> m(size_t(2 * nc) * D);
            for (int j = 0; j < nc; ++j) {
                const auto v = read_f32(mq[size_t(j)], "loop_msg_query");
                std::memcpy(&m[size_t(2 * j) * D], &v[size_t(a) * D], size_t(D) * 4);
                std::memcpy(&m[size_t(2 * j + 1) * D], &v[size_t(b) * D], size_t(D) * 4);
            }
            return m;
        };
        T["loop_msg_q.weight"] = built({uint64_t(D), uint64_t(2 * nc)}, GGML_F32, [stack] { return stack(0, 3); });
        T["loop_msg_kv_q.weight"] = built({uint64_t(D), uint64_t(2 * nc)}, GGML_F32, [stack] { return stack(1, 2); });
    }
    for (int l = 0; l < L; ++l) {
        const std::string d = "blk." + std::to_string(l) + ".";
        if (l > 0) T[d + "attn_res_q.weight"] = at(d + "attn_res_query.weight");
        T[d + "ffn_res_q.weight"] = at(d + "ffn_res_query.weight");
        if (full[size_t(l)] == '0') {
            T[d + "attn_norm.weight"] = at(d + "attn_norm.weight");
            T[d + "attn_k_conv.weight"] = at(d + "attn_k_conv.weight");  // [C][4], tap 3 = current token (the folder's order)
            T[d + "attn_v_conv.weight"] = at(d + "attn_v_conv.weight");
        } else {
            T[d + "attn_q_in_norm.weight"] = at(d + "attn_q_inp_norm.weight");
            T[d + "attn_k_in_norm.weight"] = at(d + "attn_k_inp_norm.weight");
            T[d + "attn_v_in_norm.weight"] = at(d + "attn_v_inp_norm.weight");
            for (const char * kv_ : {"k", "v"}) {
                const GgufTensor c = at(d + "attn_" + kv_ + "_conv.weight");
                if (c.ne.size() != 2) throw std::runtime_error("inkling2 GGUF: " + d + "attn_" + kv_ + "_conv.weight shape");
                const uint64_t taps = c.ne[0], ch = c.ne[1];
                const std::string nm = d + "attn_" + kv_ + "_conv.weight";
                T[d + "attn_" + kv_ + "_conv_static.weight"] = built({ch, taps}, GGML_F32, [c, nm, taps, ch, read_f32] {
                    const auto v = read_f32(c, nm);
                    std::vector<float> o(v.size());
                    inkling2_unflip_static_taps(v.data(), o.data(), size_t(ch), size_t(taps));
                    return o;
                });
            }
            T[d + "attn_k_conv_proj.weight"] = dense(d + "attn_k_conv_proj.weight");
            T[d + "attn_v_conv_proj.weight"] = dense(d + "attn_v_conv_proj.weight");
        }
        for (const char * m : {"attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_rel"}) T[d + m + ".weight"] = dense(d + m + ".weight");
        T[d + "attn_sink.weight"] = dense(d + "attn_sink_proj.weight");
        {   // relative-position projection: the converter stored proj.T ([extent][d_rel]); the engine reads [d_rel][extent] BF16
            const GgufTensor r = at(d + "attn_rel_bias.weight");
            if (r.ne.size() != 2) throw std::runtime_error("inkling2 GGUF: attn_rel_bias shape");
            const uint64_t dr = r.ne[0], ext = r.ne[1];
            const std::string nm = d + "attn_rel_bias.weight";
            T[d + "attn_rel_proj.weight"] = built({ext, dr}, layout == InklingExpertLayout::gguf_rows ? GGML_F32 : GGML_BF16, [r, nm, dr, ext, read_f32] {
                const auto v = read_f32(r, nm);
                std::vector<float> o(v.size());
                for (uint64_t e = 0; e < ext; ++e)
                    for (uint64_t k = 0; k < dr; ++k) o[k * ext + e] = v[e * dr + k];
                return o;
            }, nm);
        }
        T[d + "attn_rel_clip.weight"] = layout == InklingExpertLayout::gguf_rows ? at(d + "attn_rel_clip.weight") : as_bf16(d + "attn_rel_clip.weight");
        T[d + "attn_q_clip.weight"] = layout == InklingExpertLayout::gguf_rows ? at(d + "attn_q_clip.weight") : as_bf16(d + "attn_q_clip.weight");
        T[d + "attn_post_conv.weight"] = at(d + "attn_post_conv.weight");
        T[d + "ffn_post_conv.weight"] = at(d + "ffn_post_conv.weight");
        T[d + "ffn_norm.weight"] = at(d + "ffn_norm.weight");
        T[d + "ffn_gate_inp.weight"] = layout == InklingExpertLayout::gguf_rows ? at(d + "ffn_gate_inp.weight") : as_bf16(d + "ffn_gate_inp.weight");
        T[d + "exp_probs_b.bias"] = at(d + "exp_probs_b.bias");
        if (has(d + "ffn_gate_up_exps.weight")) {  // [gate rows 0 .. I); up rows I .. 2 I) per expert (the converter de-interleaved w13)
            const GgufTensor gu = at(d + "ffn_gate_up_exps.weight");
            if (gu.ne.size() != 3 || gu.ne[1] != uint64_t(2 * I)) throw std::runtime_error("inkling2 GGUF: " + d + "ffn_gate_up_exps shape " + gguf_shape_string(gu));
            T[d + "ffn_gate_exps.weight"] = experts(d + "ffn_gate_up_exps.weight", 0, uint64_t(I), d + "ffn_gate_up_exps.scale");
            T[d + "ffn_up_exps.weight"] = experts(d + "ffn_gate_up_exps.weight", uint64_t(I), uint64_t(I), d + "ffn_gate_up_exps.scale");
        } else {
            T[d + "ffn_gate_exps.weight"] = experts(d + "ffn_gate_exps.weight", 0, uint64_t(I), d + "ffn_gate_exps.scale");
            T[d + "ffn_up_exps.weight"] = experts(d + "ffn_up_exps.weight", 0, uint64_t(I), d + "ffn_up_exps.scale");
        }
        T[d + "ffn_down_exps.weight"] = experts(d + "ffn_down_exps.weight", 0, uint64_t(D), d + "ffn_down_exps.scale");
        if (layout == InklingExpertLayout::gguf_rows) {
            for (const std::string projection : {"gate", "up", "down"}) {
                const std::string dest = d + "ffn_" + projection + "_exps";
                const std::string source = projection != "down" && has(d + "ffn_gate_up_exps.weight")
                    ? d + "ffn_gate_up_exps.scale" : dest + ".scale";
                if (T.at(dest + ".weight").type != GGML_NVFP4 || !has(source)) continue;
                auto scale = at(source);
                if (scale.type != GGML_F32 || scale.ne != std::vector<uint64_t>{uint64_t(E)})
                    throw std::runtime_error("inkling2 GGUF: " + source + " is not F32 [experts]");
                T[dest + ".scale"] = std::move(scale);
            }
        }
        if (l >= core0 && l < core1)
            for (const char * g : {"q", "k", "v", "ffn"}) {
                const std::string s = d + "loop_" + g + "_ctrl_", o = d + "loop_ctrl_" + g + "_";
                T[o + "down.weight"] = layout == InklingExpertLayout::gguf_rows ? at(s + "down.weight") : as_bf16(s + "down.weight");
                T[o + "gain.weight"] = layout == InklingExpertLayout::gguf_rows ? at(s + "gain.weight") : as_bf16(s + "gain.weight");
                T[o + "forget.weight"] = layout == InklingExpertLayout::gguf_rows ? at(s + "forget.weight") : as_bf16(s + "forget.weight");
            }
    }
    for (const auto & [t, c] : dense_converted)
        notes.push_back(std::to_string(c) + " dense tensor(s) " + t + (t == std::string("Q8_0") ? " read into BF16" : " dequantised to BF16") +
                        " (BF16 rounding of the stored values)");
    f.kv = std::move(kv);
    f.tensors = std::move(T);
    return notes;
}

}  // namespace tqllm
