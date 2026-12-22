// #322: the per-modality mmproj layout (clip.vision.projector_type "muse-glimmer-1.5", mm.0/1/2, one patch embedding per
// temporal frame) is mapped onto the muse_glimmer layout vision_muse.cpp reads; other files are left alone.
#include "mmproj_compat.hpp"

#include <cstdio>
#include <cstring>

using namespace tqllm;

static GgufTensor f32_tensor(std::vector<uint64_t> ne, std::vector<float> v) {
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = std::move(ne);
    t.bytes = v.size() * sizeof(float);
    t.make = [v]() { std::vector<char> b(v.size() * sizeof(float)); std::memcpy(b.data(), v.data(), b.size()); return b; };
    return t;
}

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char * what) { if (!ok) { std::printf("FAIL %s\n", what); ++failures; } };
    // patch 1x1, 2 channels, D = 2: per frame (kx, ky, c, D) = (1, 1, 2, 2); values say frame / channel / row
    {  // #279: discovery and the loader read the projector type the same way, under either key layout
        GgufFile a, b, c, d;
        a.kv["clip.projector_type"].str = "muse_glimmer";
        b.kv["clip.vision.projector_type"].str = "muse-glimmer-1.5";
        c.kv["clip.vision.projector_type"].str = "other";
        check(mmproj_projector_type(a) == "muse_glimmer", "projector type: clip.projector_type");
        check(mmproj_projector_type(b) == "muse_glimmer", "projector type: per-modality muse-glimmer-1.5");
        check(mmproj_projector_type(c).empty(), "projector type: unknown per-modality value");
        check(mmproj_projector_type(d).empty(), "projector type: no key");
    }
    GgufFile f;
    f.kv["clip.vision.projector_type"].str = "muse-glimmer-1.5";
    f.tensors["v.patch_embd.weight"] = f32_tensor({1, 1, 2, 2}, {0.0f, 0.1f, 0.2f, 0.3f});    // frame 0: d0 {c0,c1}, d1 {c0,c1}
    f.tensors["v.patch_embd.weight.1"] = f32_tensor({1, 1, 2, 2}, {1.0f, 1.1f, 1.2f, 1.3f});  // frame 1
    f.tensors["mm.0.weight"] = f32_tensor({1, 1}, {7.0f});
    f.tensors["mm.1.weight"] = f32_tensor({1, 1}, {8.0f});
    f.tensors["mm.2.weight"] = f32_tensor({1, 1}, {9.0f});
    // Q weight: 2 heads, hd 4, 1 column; file rows per head are (hd/2, 2) pairs: values encode (h, j, i) as 100h + 10j + i
    f.kv["clip.vision.attention.head_count"].num = 2;
    f.tensors["v.blk.0.attn_q.weight"] = f32_tensor({1, 8}, {0, 1, 10, 11, 100, 101, 110, 111});
    f.tensors["v.blk.0.attn_q.bias"] = f32_tensor({8}, {0, 1, 10, 11, 100, 101, 110, 111});
    check(normalize_mmproj(f), "per-modality Muse mmproj is normalized");
    check(f.kv.count("clip.projector_type") && f.kv.at("clip.projector_type").str == "muse_glimmer", "projector key -> muse_glimmer");
    check(f.tensors.count("mm.fc1.weight") && f.tensors.count("mm.fc2.weight") && f.tensors.count("mm.proj.weight") &&
              !f.tensors.count("mm.0.weight"), "mm.0/1/2 -> mm.fc1/fc2/proj");
    check(!f.tensors.count("v.patch_embd.weight.1"), "second frame tensor folded in");
    const GgufTensor & p = f.tensors.at("v.patch_embd.weight");
    check(p.ne == std::vector<uint64_t>({4, 2}) && p.type == GGML_F32, "patch embedding is (2 * 3pp, D) F32");
    const auto raw = f.read(p);
    std::vector<float> w(raw.size() / sizeof(float));
    std::memcpy(w.data(), raw.data(), raw.size());
    const std::vector<float> want = {0.0f, 0.1f, 1.0f, 1.1f, 0.2f, 0.3f, 1.2f, 1.3f};  // per row: frame 0, then frame 1
    check(w == want, "per output row: frame 0 then frame 1, (c, ky, kx) order kept");
    for (const char * qn : {"v.blk.0.attn_q.weight", "v.blk.0.attn_q.bias"}) {
        const auto q = f.read(f.tensors.at(qn));
        std::vector<float> qv(8); std::memcpy(qv.data(), q.data(), 32);
        // ours per head: (2, hd/2) = i major: (h, i=0, j=0..1) then (h, i=1, j=0..1)
        check(qv == std::vector<float>({0, 10, 1, 11, 100, 110, 101, 111}), "Q rows per head (hd/2, 2) -> (2, hd/2)");
    }
    std::vector<float> m;
    { const auto r = f.read(f.tensors.at("mm.fc2.weight")); m.resize(1); std::memcpy(m.data(), r.data(), 4); }
    check(m[0] == 8.0f, "mm.1 data is mm.fc2");
    // a file already in the muse_glimmer layout, and a different projector, are left alone
    GgufFile g;
    g.kv["clip.projector_type"].str = "muse_glimmer";
    g.tensors["mm.0.weight"] = f32_tensor({1, 1}, {1.0f});
    check(!normalize_mmproj(g) && g.tensors.count("mm.0.weight"), "muse_glimmer layout untouched");
    GgufFile h;
    h.kv["clip.vision.projector_type"].str = "qwen3vl_merger";
    check(!normalize_mmproj(h) && !h.kv.count("clip.projector_type"), "other per-modality projector untouched");
    std::printf("mmproj compat: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
