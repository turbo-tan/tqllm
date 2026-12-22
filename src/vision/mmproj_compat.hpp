#pragma once
// mmproj GGUFs written with the per-modality key layout (clip.vision.projector_type, numbered projector tensors
// mm.0/1/2, one patch-embedding tensor per temporal frame) mapped onto the names the vision encoders read (#322: the
// ISTA-DASLab GSQ-RCO Muse-Glimmer-1.5 mmproj). Host only; runs before the projector dispatch.
#include "dequant.hpp"
#include "gguf.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

// The projector type a file is read as: clip.projector_type, or for the per-modality layout the type it is normalized to
// ("muse-glimmer-1.5" -> "muse_glimmer"); "" when neither key names a known projector. tqserve's mmproj discovery and
// normalize_mmproj agree through this one function (#279: Meta's official mmproj only has the per-modality key).
inline std::string mmproj_projector_type(const GgufFile & f) {
    if (const auto it = f.kv.find("clip.projector_type"); it != f.kv.end()) return it->second.str;
    const auto it = f.kv.find("clip.vision.projector_type");
    return it != f.kv.end() && it->second.str == "muse-glimmer-1.5" ? "muse_glimmer" : "";
}

// Muse-Glimmer-1.5 under the per-modality layout -> the "muse_glimmer" layout:
//   clip.vision.projector_type "muse-glimmer-1.5"  -> clip.projector_type "muse_glimmer"
//   mm.0 / mm.1 / mm.2 .weight                      -> mm.fc1 / mm.fc2 / mm.proj .weight
//   v.patch_embd.weight + .weight.1 (each kx, ky, c, D) -> one (2 * 3 * p * p, D) F32 tensor, per output row frame 0 then
//   frame 1, each frame in (c, ky, kx) order: the [temporal][c][ky][kx] patch layout of vision_muse.cpp
// Returns true when it changed the file. Files already in the muse_glimmer layout are left alone.
inline bool normalize_mmproj(GgufFile & f) {
    if (f.kv.count("clip.projector_type") || mmproj_projector_type(f) != "muse_glimmer") return false;
    f.kv["clip.projector_type"].str = "muse_glimmer";
    const char * from[3] = {"mm.0.weight", "mm.1.weight", "mm.2.weight"};
    const char * to[3] = {"mm.fc1.weight", "mm.fc2.weight", "mm.proj.weight"};
    for (int i = 0; i < 3; ++i) {
        const auto t = f.tensors.find(from[i]);
        if (t == f.tensors.end() || f.tensors.count(to[i])) continue;
        f.tensors[to[i]] = t->second;
        f.tensors.erase(t);
    }
    const auto a = f.tensors.find("v.patch_embd.weight"), b = f.tensors.find("v.patch_embd.weight.1");
    if (a != f.tensors.end() && b != f.tensors.end()) {
        const GgufTensor t0 = a->second, t1 = b->second;
        if (t0.ne.size() != 4 || t0.ne != t1.ne)
            throw std::runtime_error("mmproj: per-frame patch embeddings need equal (kx, ky, c, D) shapes");
        const uint64_t pp = t0.ne[0] * t0.ne[1] * t0.ne[2], D = t0.ne[3];
        const GgufFile * src = &f;  // read during the encoder's load, while `f` is alive
        GgufTensor m;
        m.type = GGML_F32;
        m.ne = {2 * pp, D};
        m.bytes = 2 * pp * D * sizeof(float);
        m.make = [src, t0, t1, pp, D]() {
            std::vector<float> w0(pp * D), w1(pp * D);
            const auto r0 = src->read(t0), r1 = src->read(t1);
            dequantize_host(t0.type, r0.data(), w0.data(), int64_t(pp * D));
            dequantize_host(t1.type, r1.data(), w1.data(), int64_t(pp * D));
            std::vector<char> out(2 * pp * D * sizeof(float));
            auto * o = reinterpret_cast<float *>(out.data());
            for (uint64_t d = 0; d < D; ++d) {
                std::memcpy(o + d * 2 * pp, w0.data() + d * pp, pp * sizeof(float));
                std::memcpy(o + d * 2 * pp + pp, w1.data() + d * pp, pp * sizeof(float));
            }
            return out;
        };
        f.tensors.erase("v.patch_embd.weight.1");
        f.tensors["v.patch_embd.weight"] = std::move(m);
    }
    // Q / K rows: each head stored as (hd/2, 2) interleaved pairs (the RoPE permutation of llama.cpp-style converters);
    // the encoder wants (2, hd/2): row (h, i, j) of ours is row (h, j, i) of the file. Whole rows move (weights and
    // biases), so quantized rows are not touched.
    const int heads = f.kv.count("clip.vision.attention.head_count") ? int(f.num("clip.vision.attention.head_count")) : 0;
    for (int l = 0; f.tensors.count("v.blk." + std::to_string(l) + ".attn_q.weight"); ++l)
        for (const char * part : {"attn_q.weight", "attn_q.bias", "attn_k.weight", "attn_k.bias"}) {
            const std::string name = "v.blk." + std::to_string(l) + "." + part;
            const auto t = f.tensors.find(name);
            if (t == f.tensors.end()) continue;
            const GgufTensor src_t = t->second;
            const uint64_t rows = src_t.ne.size() >= 2 ? src_t.ne[1] : src_t.ne.at(0);
            if (heads <= 0 || rows % uint64_t(2 * heads) || src_t.bytes % rows)
                throw std::runtime_error("mmproj: cannot undo the Q/K head permutation of " + name);
            const uint64_t hd = rows / uint64_t(heads), unit = src_t.bytes / rows;
            const GgufFile * src = &f;
            GgufTensor m = src_t;
            m.parts.clear(); m.header.clear();
            m.make = [src, src_t, rows, hd, unit]() {
                const auto in = src->read(src_t);
                std::vector<char> out(in.size());
                for (uint64_t r = 0; r < rows; ++r) {
                    const uint64_t h = r / hd, i = (r % hd) / (hd / 2), j = r % (hd / 2);
                    std::memcpy(out.data() + r * unit, in.data() + (h * hd + j * 2 + i) * unit, unit);
                }
                return out;
            };
            t->second = std::move(m);
        }
    return true;
}

}  // namespace tqllm
