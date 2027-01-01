#include "muse_arch.hpp"
#include "muse_qsa.hpp"
#include "muse_cpu.hpp"
#include "hf_folder.hpp"
#include "x3_decode.hpp"
#include "platform/os_file.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

GgufValue num_val(double v) {
    GgufValue gv;
    gv.num = v;
    return gv;
}

GgufValue str_val(const std::string & s) {
    GgufValue gv;
    gv.str = s;
    return gv;
}

GgufValue arr_val(const std::vector<double> & a) {
    GgufValue gv;
    gv.arr = a;
    return gv;
}

void add_dummy_tensor(GgufFile & f, const std::string & name, std::vector<uint64_t> ne, uint32_t type = GGML_BF16) {
    GgufTensor t;
    t.type = type;
    t.ne = std::move(ne);
    uint64_t elems = 1;
    for (uint64_t d : t.ne) {
        elems *= d;
    }
    t.bytes = elems * (type == GGML_F32 ? 4u : 2u);
    f.tensors[name] = std::move(t);
}

void add_f32_tensor(GgufFile & f, const std::string & name, std::vector<uint64_t> ne, std::vector<float> vals) {
    uint64_t elems = 1;
    for (uint64_t d : ne) {
        elems *= d;
    }
    assert(vals.size() == elems);
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = std::move(ne);
    t.bytes = elems * sizeof(float);
    std::vector<char> raw(t.bytes);
    std::memcpy(raw.data(), vals.data(), t.bytes);
    t.make = [raw = std::move(raw)]() { return raw; };
    f.tensors[name] = std::move(t);
}

GgufFile make_synthetic_glimmer(uint32_t n_layer, uint32_t n_embd, uint32_t n_head, uint32_t n_head_kv,
                                uint32_t head_dim, uint32_t n_ff, uint32_t vocab, uint32_t n_swa,
                                bool fused_qkv, bool array_pattern = true) {
    GgufFile f;
    f.kv["general.architecture"] = str_val("muse-glimmer");
    f.kv["muse-glimmer.block_count"] = num_val(n_layer);
    f.kv["muse-glimmer.vocab_size"] = num_val(vocab);
    f.kv["muse-glimmer.context_length"] = num_val(131072);
    f.kv["muse-glimmer.embedding_length"] = num_val(n_embd);
    f.kv["muse-glimmer.feed_forward_length"] = num_val(n_ff);
    f.kv["muse-glimmer.attention.head_count"] = num_val(n_head);
    f.kv["muse-glimmer.attention.head_count_kv"] = num_val(n_head_kv);
    f.kv["muse-glimmer.attention.key_length"] = num_val(head_dim);
    f.kv["muse-glimmer.attention.value_length"] = num_val(head_dim);
    f.kv["muse-glimmer.attention.layer_norm_rms_epsilon"] = num_val(1e-6);
    f.kv["muse-glimmer.attention.sliding_window"] = num_val(n_swa);
    if (array_pattern) {
        std::vector<double> pat(n_layer, 0.0);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pat[i] = ((i % 4u) < 3u) ? 1.0 : 0.0;
        }
        f.kv["muse-glimmer.attention.sliding_window_pattern"] = arr_val(pat);
    } else {
        f.kv["muse-glimmer.attention.sliding_window_pattern"] = num_val(4);
    }
    f.kv["muse-glimmer.rope.freq_base"] = num_val(10000.0);
    f.kv["muse-glimmer.rope.freq_base_swa"] = num_val(10000.0);
    f.kv["muse-glimmer.logit_scale"] = num_val(0.25);
    f.kv["muse-glimmer.final_logit_softcapping"] = num_val(30.0);

    const MuseHparams hp = muse_parse_hparams(f);
    for (const auto & spec : muse_expected_tensors(hp, fused_qkv)) {
        add_dummy_tensor(f, spec.name, spec.ne);
    }
    return f;
}

GgufFile make_synthetic_spark(uint32_t n_layer, uint32_t n_embd, uint32_t moe_latent, uint32_t n_expert,
                              uint32_t n_expert_used, uint32_t n_ff_exp) {
    GgufFile f;
    f.kv["general.architecture"] = str_val("muse-spark");
    f.kv["muse-spark.block_count"] = num_val(n_layer);
    f.kv["muse-spark.vocab_size"] = num_val(202752);
    f.kv["muse-spark.context_length"] = num_val(131072);
    f.kv["muse-spark.embedding_length"] = num_val(n_embd);
    f.kv["muse-spark.attention.head_count"] = num_val(64);
    f.kv["muse-spark.attention.head_count_kv"] = num_val(8);
    f.kv["muse-spark.attention.key_length"] = num_val(128);
    f.kv["muse-spark.attention.value_length"] = num_val(128);
    f.kv["muse-spark.attention.layer_norm_rms_epsilon"] = num_val(1e-6);
    f.kv["muse-spark.post_norm_eps"] = num_val(1e-8);
    f.kv["muse-spark.attention.sliding_window"] = num_val(2048);
    std::vector<double> pat(n_layer, 0.0);
    for (uint32_t i = 0; i < n_layer; ++i) {
        pat[i] = ((i % 4u) < 3u) ? 1.0 : 0.0;
    }
    f.kv["muse-spark.attention.sliding_window_pattern"] = arr_val(pat);
    f.kv["muse-spark.rope.freq_base_swa"] = num_val(10000.0);
    f.kv["muse-spark.logit_scale"] = num_val(0.25);
    f.kv["muse-spark.final_logit_softcapping"] = num_val(30.0);
    f.kv["muse-spark.moe_latent_size"] = num_val(moe_latent);
    f.kv["muse-spark.expert_count"] = num_val(n_expert);
    f.kv["muse-spark.expert_used_count"] = num_val(n_expert_used);
    f.kv["muse-spark.expert_feed_forward_length"] = num_val(n_ff_exp);
    f.kv["muse-spark.expert_weights_scale"] = num_val(1.0);
    f.kv["muse-spark.expert_gating_func"] = num_val(2);
    f.kv["muse-spark.expert_weights_norm"] = num_val(1);

    const MuseHparams hp = muse_parse_hparams(f);
    for (const auto & spec : muse_expected_tensors(hp, false)) {
        add_dummy_tensor(f, spec.name, spec.ne);
    }
    return f;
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

GgufFile make_runnable_mini_glimmer(bool fused_qkv, uint32_t n_swa, float softcap) {
    const uint32_t L = 4;
    const uint32_t H = 16;
    const uint32_t NH = 2;
    const uint32_t NKV = 1;
    const uint32_t HD = 8;
    const uint32_t FF = 24;
    const uint32_t V = 16;
    const uint32_t QD = NH * HD;
    const uint32_t KD = NKV * HD;

    GgufFile f;
    f.kv["general.architecture"] = str_val("muse-glimmer");
    f.kv["muse-glimmer.block_count"] = num_val(L);
    f.kv["muse-glimmer.vocab_size"] = num_val(V);
    f.kv["muse-glimmer.context_length"] = num_val(64);
    f.kv["muse-glimmer.embedding_length"] = num_val(H);
    f.kv["muse-glimmer.feed_forward_length"] = num_val(FF);
    f.kv["muse-glimmer.attention.head_count"] = num_val(NH);
    f.kv["muse-glimmer.attention.head_count_kv"] = num_val(NKV);
    f.kv["muse-glimmer.attention.key_length"] = num_val(HD);
    f.kv["muse-glimmer.attention.value_length"] = num_val(HD);
    f.kv["muse-glimmer.attention.layer_norm_rms_epsilon"] = num_val(1e-6);
    f.kv["muse-glimmer.attention.sliding_window"] = num_val(n_swa);
    f.kv["muse-glimmer.attention.sliding_window_pattern"] = arr_val({1.0, 1.0, 1.0, 0.0});
    f.kv["muse-glimmer.rope.freq_base"] = num_val(10000.0);
    f.kv["muse-glimmer.rope.freq_base_swa"] = num_val(10000.0);
    f.kv["muse-glimmer.logit_scale"] = num_val(0.5);
    f.kv["muse-glimmer.final_logit_softcapping"] = num_val(softcap);

    add_f32_tensor(f, "token_embd.weight", {H, V}, det_values(H * V, 1, 0.4f));
    add_f32_tensor(f, "output_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32_tensor(f, "output.weight", {H, V}, det_values(H * V, 2, 0.3f));

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint32_t base = 100u + l * 20u;
        add_f32_tensor(f, p + "attn_norm.weight", {H}, std::vector<float>(H, 1.05f));
        add_f32_tensor(f, p + "attn_post_norm.weight", {H}, std::vector<float>(H, 0.95f));
        auto qv = det_values(H * QD, base + 1, 0.2f);
        auto kv = det_values(H * KD, base + 2, 0.2f);
        auto vv = det_values(H * KD, base + 3, 0.2f);
        if (fused_qkv) {
            std::vector<float> qkv;
            qkv.reserve(qv.size() + kv.size() + vv.size());
            qkv.insert(qkv.end(), qv.begin(), qv.end());
            qkv.insert(qkv.end(), kv.begin(), kv.end());
            qkv.insert(qkv.end(), vv.begin(), vv.end());
            add_f32_tensor(f, p + "attn_qkv.weight", {H, QD + 2u * KD}, std::move(qkv));
        } else {
            add_f32_tensor(f, p + "attn_q.weight", {H, QD}, std::move(qv));
            add_f32_tensor(f, p + "attn_k.weight", {H, KD}, std::move(kv));
            add_f32_tensor(f, p + "attn_v.weight", {H, KD}, std::move(vv));
        }
        add_f32_tensor(f, p + "attn_output.weight", {QD, H}, det_values(QD * H, base + 4, 0.2f));
        add_f32_tensor(f, p + "attn_q_norm.weight", {HD}, std::vector<float>(HD, 1.5f));
        add_f32_tensor(f, p + "attn_k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        add_f32_tensor(f, p + "attn_gate.weight", {H, QD}, det_values(H * QD, base + 5, 0.25f));
        add_f32_tensor(f, p + "ffn_norm.weight", {H}, std::vector<float>(H, 1.0f));
        add_f32_tensor(f, p + "ffn_post_norm.weight", {H}, std::vector<float>(H, 0.9f));
        add_f32_tensor(f, p + "ffn_gate.weight", {H, FF}, det_values(H * FF, base + 6, 0.2f));
        add_f32_tensor(f, p + "ffn_up.weight", {H, FF}, det_values(H * FF, base + 7, 0.2f));
        add_f32_tensor(f, p + "ffn_down.weight", {FF, H}, det_values(FF * H, base + 8, 0.2f));
    }
    return f;
}

template <class Fn>
void expect_throws(Fn && fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    assert(threw);
}

const MuseTierFit & find_tier(const MuseMemoryPlan & plan, const std::string & name) {
    for (const auto & t : plan.tiers) {
        if (name == t.name) {
            return t;
        }
    }
    assert(false && "tier not found");
    return plan.tiers[0];
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct StTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<char> bytes;
};

void write_safetensors_file(const std::filesystem::path & path, const std::map<std::string, StTensor> & ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    bool first = true;
    for (const auto & [name, t] : ts) {
        if (!first) hdr += ",";
        first = false;
        const uint64_t end = off + t.bytes.size();
        hdr += "\"" + name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(t.shape[i]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    std::ofstream out(path, std::ios::binary);
    assert(out.good());
    out.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
    out.write(hdr.data(), std::streamsize(hdr.size()));
    for (const auto & [name, t] : ts) {
        (void) name;
        out.write(t.bytes.data(), std::streamsize(t.bytes.size()));
    }
    out.flush();
    assert(out.good());
}

StTensor st_bf16(const std::vector<uint64_t> & shape, const std::vector<float> & vals) {
    std::vector<char> b(vals.size() * 2u);
    auto * p = reinterpret_cast<uint16_t *>(b.data());
    for (size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_bf16(vals[i]);
    return {"BF16", shape, std::move(b)};
}

}  // namespace

int main() {
    // 1. Muse Glimmer 30B: 52 dense layers, 3:1 SWA/global pattern, unfused QKV, optional vision metadata.
    {
        GgufFile g30 = make_synthetic_glimmer(52, 5120, 40, 8, 128, 24576, 202752, 2048, false, true);
        g30.kv["clip.projector_type"] = str_val("muse-glimmer");
        g30.kv["clip.vision.attention.layer_norm_epsilon"] = num_val(1e-6);
        g30.kv["clip.vision.spatial_merge_size"] = num_val(2);
        g30.kv["clip.vision.patch_size"] = num_val(14);
        muse_validate_gguf(g30);

        const MuseHparams hp = muse_parse_hparams(g30);
        assert(hp.arch_kind == MuseArchKind::Glimmer);
        assert(hp.variant == MuseVariant::Glimmer30B);
        assert(std::string(muse_variant_name(hp.variant)) == "muse-glimmer-30b");
        assert(!hp.has_moe());
        assert(hp.n_layer == 52);
        assert(hp.n_ctx == 131072);
        assert(hp.swa_layer_count() == 39);
        assert(hp.global_layer_count() == 13);
        assert(hp.is_swa(0) && hp.is_swa(1) && hp.is_swa(2) && !hp.is_swa(3));
        assert(hp.uses_rope(0) && hp.uses_rope(2) && !hp.uses_rope(3));
        assert(hp.is_swa(50) && !hp.is_swa(51));
        assert(std::fabs(hp.f_post_norm_eps - 1e-8f) < 1e-12f);
        assert(hp.vision.has_vision);
        assert(hp.vision.projector_type == "muse-glimmer");
        assert(hp.vision.spatial_merge_size == 2);
        assert(hp.vision.patch_temporal == 2);
        assert(hp.vision.sparse_factor == 4);
        assert(!muse_uses_fused_qkv(g30, hp));
        assert(muse_required_tensors(hp, false).size() == 3u + 52u * 14u);
    }

    // 2. Muse Glimmer 30B with scalar sliding_window_pattern = 4 and fused QKV (--fuse-qkv).
    {
        GgufFile g30_fused = make_synthetic_glimmer(52, 5120, 40, 8, 128, 24576, 202752, 2048, true, false);
        muse_validate_gguf(g30_fused);
        const MuseHparams hp = muse_parse_hparams(g30_fused);
        assert(hp.swa_layer_count() == 39);
        assert(hp.global_layer_count() == 13);
        assert(muse_uses_fused_qkv(g30_fused, hp));
        assert(muse_required_tensors(hp, true).size() == 3u + 52u * 12u);

        // Omitting sliding_window_pattern defaults to period 4 (matching llama.cpp muse-glimmer.cpp).
        g30_fused.kv.erase("muse-glimmer.attention.sliding_window_pattern");
        const MuseHparams hp_def = muse_parse_hparams(g30_fused);
        assert(hp_def.is_swa_layer == hp.is_swa_layer);
    }

    // 3. Muse Spark 816B-A42B family variant (62 layers, latent-space MoE).
    {
        GgufFile spark = make_synthetic_spark(62, 8192, 4096, 256, 8, 2048);
        muse_validate_gguf(spark);
        const MuseHparams hp = muse_parse_hparams(spark);
        assert(hp.arch_kind == MuseArchKind::Spark);
        assert(hp.variant == MuseVariant::Spark816B_A42B);
        assert(std::string(muse_variant_name(hp.variant)) == "muse-spark-816b-a42b");
        assert(hp.has_moe());
        assert(hp.moe_latent_size == 4096);
        assert(hp.n_expert == 256 && hp.n_expert_used == 8);
        assert(muse_required_tensors(hp, false).size() == 3u + 62u * 23u);
    }

    // 4. Memory-budget planner across 16 GB / 24 GB / GB10 / Mac tiers.
    {
        GgufFile g30 = make_synthetic_glimmer(52, 5120, 40, 8, 128, 24576, 202752, 2048, false, true);
        const MuseHparams hp = muse_parse_hparams(g30);
        const uint64_t params = muse_text_param_count(hp);
        assert(params > 25000000000ull && params < 30000000000ull);

        const uint64_t tq3_bytes = muse_estimate_weights_bytes(hp, 4.25, 6.5625);
        const uint64_t bf16_bytes = muse_estimate_weights_bytes(hp, 16.0, 16.0);
        assert(tq3_bytes > (13ull << 30) && tq3_bytes < (16ull << 30));
        assert(bf16_bytes > (48ull << 30) && bf16_bytes < (60ull << 30));

        // SWA ring buffer dramatically cuts KV cache at 32K context (39 SWA layers capped at ring vs 13 global).
        const MuseMemoryPlan ring_32k = muse_plan_memory(hp, tq3_bytes, 32768, 1, 2, true, 0);
        const MuseMemoryPlan full_32k = muse_plan_memory(hp, tq3_bytes, 32768, 1, 2, false, 0);
        assert(ring_32k.swa_ring_positions < 32768u);
        assert(ring_32k.kv_bytes_total * 2u < full_32k.kv_bytes_total);

        // TQ3_4S @ 32K text-only fits comfortably on 24 GB 3090, GB10, Mac 48 GB, Mac 128 GB;
        // exceeds 16 GB 5060 Ti at 32K BF16 KV.
        assert(!find_tier(ring_32k, "16gb_5060ti").fits);
        assert(find_tier(ring_32k, "24gb_3090").fits);
        assert(find_tier(ring_32k, "gb10_128gb").fits);
        assert(find_tier(ring_32k, "mac_48gb").fits);
        assert(find_tier(ring_32k, "mac_128gb").fits);

        // Adding 2 GiB mmproj vision projector still fits on 24 GB 3090 @ 32K with SWA ring buffer.
        const MuseMemoryPlan ring_32k_mm = muse_plan_memory(hp, tq3_bytes, 32768, 1, 2, true, 2ull << 30);
        assert(find_tier(ring_32k_mm, "24gb_3090").fits);
        assert(ring_32k_mm.total_bytes == ring_32k.total_bytes + (2ull << 30));

        // BF16 @ 8K fits on GB10 128 GB and Mac 128 GB, not on 24 GB 3090 or Mac 48 GB.
        const MuseMemoryPlan bf16_8k = muse_plan_memory(hp, bf16_bytes, 8192, 1, 2, true, 0);
        assert(!find_tier(bf16_8k, "24gb_3090").fits);
        assert(!find_tier(bf16_8k, "mac_48gb").fits);
        assert(find_tier(bf16_8k, "gb10_128gb").fits);
        assert(find_tier(bf16_8k, "mac_128gb").fits);
    }

    // 5. CPU reference forward pass: determinism, softcap bound, fused==unfused QKV, SWA eviction.
    {
        const GgufFile unfused = make_runnable_mini_glimmer(false, 2, 5.0f);
        const GgufFile fused = make_runnable_mini_glimmer(true, 2, 5.0f);
        const GgufFile wide_swa = make_runnable_mini_glimmer(false, 16, 5.0f);

        MuseCpu cpu_u(unfused);
        MuseCpu cpu_f(fused);
        MuseCpu cpu_w(wide_swa);

        const uint32_t seq[4] = {1, 5, 9, 3};
        std::vector<float> logits_u, logits_f, logits_w;
        for (int t = 0; t < 4; ++t) {
            logits_u = cpu_u.step(seq[t]);
            logits_f = cpu_f.step(seq[t]);
            logits_w = cpu_w.step(seq[t]);
            assert(logits_u.size() == 16);
            for (size_t i = 0; i < logits_u.size(); ++i) {
                assert(std::isfinite(logits_u[i]));
                assert(std::fabs(logits_u[i]) < 5.0f);
                assert(std::fabs(logits_u[i] - logits_f[i]) < 1e-6f);
            }
            if (t < 2) {
                // Within window n_swa=2, narrow and wide SWA match identically.
                for (size_t i = 0; i < logits_u.size(); ++i) {
                    assert(std::fabs(logits_u[i] - logits_w[i]) < 1e-6f);
                }
            }
        }
        // Past window n_swa=2 (t=3), sliding window eviction diverges from wide window.
        float max_diff = 0.0f;
        for (size_t i = 0; i < logits_u.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(logits_u[i] - logits_w[i]));
        }
        assert(max_diff > 1e-5f);

        // Reset reproduces identical logits.
        cpu_u.reset();
        std::vector<float> replay;
        for (int t = 0; t < 4; ++t) {
            replay = cpu_u.step(seq[t]);
        }
        for (size_t i = 0; i < logits_u.size(); ++i) {
            assert(std::fabs(logits_u[i] - replay[i]) < 1e-6f);
        }
    }

    // 6. Negative validation cases.
    {
        // Wrong architecture.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.kv["general.architecture"] = str_val("llama");
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }
    {
        // Zero block_count.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.kv["muse-glimmer.block_count"] = num_val(0);
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }
    {
        // GQA head_count not divisible by head_count_kv.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.kv["muse-glimmer.attention.head_count_kv"] = num_val(3);
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }
    {
        // Mismatched key_length != value_length.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.kv["muse-glimmer.attention.value_length"] = num_val(32);
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }
    {
        // Odd head_dim rejected.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.kv["muse-glimmer.attention.key_length"] = num_val(15);
        bad.kv["muse-glimmer.attention.value_length"] = num_val(15);
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }
    {
        // sliding_window_pattern length mismatch.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.kv["muse-glimmer.attention.sliding_window_pattern"] = arr_val({1.0, 0.0});
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }
    {
        // sliding_window == 0 when SWA layers exist.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.kv["muse-glimmer.attention.sliding_window"] = num_val(0);
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }
    {
        // Non-positive logit_scale.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.kv["muse-glimmer.logit_scale"] = num_val(0.0);
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }
    {
        // Negative softcapping.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.kv["muse-glimmer.final_logit_softcapping"] = num_val(-1.0);
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }
    {
        // Missing required attn_gate tensor.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.tensors.erase("blk.0.attn_gate.weight");
        expect_throws([&] { muse_validate_gguf(bad); });
    }
    {
        // Missing required attn_post_norm tensor.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.tensors.erase("blk.2.attn_post_norm.weight");
        expect_throws([&] { muse_validate_gguf(bad); });
    }
    {
        // Wrong shape on attn_gate tensor.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, false);
        bad.tensors["blk.0.attn_gate.weight"].ne = {64, 32};
        expect_throws([&] { muse_validate_gguf(bad); });
    }
    {
        // Mixed fused + unfused QKV rejected.
        GgufFile bad = make_synthetic_glimmer(4, 64, 4, 2, 16, 128, 32, 8, true);
        add_dummy_tensor(bad, "blk.0.attn_q.weight", {64, 64});
        expect_throws([&] { muse_validate_gguf(bad); });
    }
    {
        // Invalid Muse Spark MoE expert_used_count > expert_count.
        GgufFile bad = make_synthetic_spark(4, 512, 256, 8, 4, 128);
        bad.kv["muse-spark.expert_used_count"] = num_val(16);
        expect_throws([&] { (void) muse_parse_hparams(bad); });
    }

    // 7. Muse-Glimmer-1.5-30B parameters: H=6656, FF=19968, NH=32, NKV=2 (16:1), V=202048,
    // 1M context, NeoX RoPE (interleaved=0), post_norm_eps=1e-8, logit_scale=0.196116..., softcap=20.
    {
        GgufFile g15 = make_synthetic_glimmer(52, 6656, 32, 2, 128, 19968, 202048, 2048, false, true);
        g15.kv["muse-glimmer.context_length"] = num_val(1048576);
        g15.kv["muse-glimmer.attention.layer_norm_rms_epsilon"] = num_val(1e-5);
        g15.kv["muse-glimmer.post_norm_eps"] = num_val(1e-8);
        g15.kv["muse-glimmer.rope.freq_base"] = num_val(0.0);
        g15.kv["muse-glimmer.rope.freq_base_swa"] = num_val(500000.0);
        g15.kv["muse-glimmer.rope.interleaved"] = num_val(0);
        g15.kv["muse-glimmer.logit_scale"] = num_val(0.19611613513818404);
        g15.kv["muse-glimmer.final_logit_softcapping"] = num_val(20.0);
        muse_validate_gguf(g15);

        const MuseHparams hp = muse_parse_hparams(g15);
        assert(hp.variant == MuseVariant::Glimmer30B);
        assert(hp.n_embd == 6656 && hp.n_ff == 19968);
        assert(hp.n_head == 32 && hp.n_head_kv == 2 && hp.n_embd_head_k == 128);
        assert(hp.vocab_size == 202048 && hp.n_ctx == 1048576);
        assert(!hp.interleaved_rope);
        assert(std::fabs(hp.attn_scale() - 1.0f / std::sqrt(128.0f)) < 1e-7f);
        assert(std::fabs(hp.f_norm_rms_eps - 1e-5f) < 1e-10f);
        assert(std::fabs(hp.f_post_norm_eps - 1e-8f) < 1e-12f);
        assert(std::fabs(hp.f_logit_scale - 0.19611613513818404f) < 1e-7f);
        assert(std::fabs(hp.f_final_logit_softcapping - 20.0f) < 1e-6f);
        assert(hp.rope_freq_base == 0.0f && std::fabs(hp.rope_freq_base_swa - 500000.0f) < 1e-2f);

        // TQT3-3090 (~11.96 GB) @ 32K ctx fits 24 GB RTX 3090 with > 10 GiB headroom.
        const uint64_t tqt3_bytes = 12ull * 1000ull * 1000ull * 1000ull;
        const MuseMemoryPlan plan32k = muse_plan_memory(hp, tqt3_bytes, 32768, 1, 2, true, 0);
        assert(find_tier(plan32k, "24gb_3090").fits);
        assert(find_tier(plan32k, "24gb_3090").headroom_bytes > int64_t(10ull << 30));
    }

    // 8. MuseCpu NeoX rotate_half (interleaved_rope=false) vs interleaved (true).
    {
        GgufFile neox = make_runnable_mini_glimmer(false, 4, 20.0f);
        neox.kv["muse-glimmer.rope.interleaved"] = num_val(0);
        GgufFile inter = make_runnable_mini_glimmer(false, 4, 20.0f);
        inter.kv["muse-glimmer.rope.interleaved"] = num_val(1);
        MuseCpu c_neox(neox);
        MuseCpu c_inter(inter);
        assert(!c_neox.hparams().interleaved_rope);
        assert(c_inter.hparams().interleaved_rope);
        // At pos=0 (cos=1, sin=0), both match; at pos=1, NeoX diverges from interleaved.
        const auto l0_n = c_neox.step(1);
        const auto l0_i = c_inter.step(1);
        for (size_t i = 0; i < l0_n.size(); ++i) {
            assert(std::fabs(l0_n[i] - l0_i[i]) < 1e-6f);
        }
        const auto l1_n = c_neox.step(2);
        const auto l1_i = c_inter.step(2);
        float max_d = 0.0f;
        for (size_t i = 0; i < l1_n.size(); ++i) {
            max_d = std::max(max_d, std::fabs(l1_n[i] - l1_i[i]));
        }
        assert(max_d > 1e-4f);
    }

    // 9. HF MuseGlimmerForConditionalGeneration folder mapping (arch_muse_glimmer.cpp):
    //    unfolded output_norm, +1 folded per-layer norms, qk_scale=3.87 single absorption,
    //    NeoX RoPE, layer_types, layer_rope_theta, and MuseCpu parity.
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / ("tqllm_muse_hf_" + std::to_string(tqllm::os::process_id()));
        fs::remove_all(dir);
        fs::create_directories(dir);
        struct Cleanup {
            fs::path p;
            ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
        } cleanup{dir};

        const uint64_t L = 4, H = 16, NH = 2, NKV = 1, HD = 8, FF = 24, V = 16;
        const uint64_t QD = NH * HD, KD = NKV * HD;
        {
            std::ofstream cfg(dir / "config.json");
            cfg << R"({
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "text_config": {
                    "num_hidden_layers": 4,
                    "vocab_size": 16,
                    "max_position_embeddings": 1048576,
                    "hidden_size": 16,
                    "intermediate_size": 24,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 8,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "sliding_window": 2048,
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "layer_rope_theta": {"sliding_attention": 500000.0, "full_attention": 0},
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.19611613513818404,
                    "final_logit_softcapping": 20.0
                }
            })";
        }
        std::map<std::string, StTensor> ts;
        const std::string P = "model.language_model.";
        ts[P + "embed_tokens.weight"] = st_bf16({V, H}, det_values(V * H, 11, 0.3f));
        ts[P + "norm.weight"] = st_bf16({H}, std::vector<float>(H, 0.25f));
        ts["lm_head.weight"] = st_bf16({V, H}, det_values(V * H, 12, 0.25f));
        for (uint64_t l = 0; l < L; ++l) {
            const std::string s = P + "layers." + std::to_string(l) + ".";
            const uint32_t b = 200u + uint32_t(l) * 20u;
            ts[s + "input_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, 0.1f));
            ts[s + "post_attention_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, -0.05f));
            ts[s + "pre_feedforward_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, 0.0f));
            ts[s + "post_feedforward_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, -0.1f));
            ts[s + "self_attn.q_proj.weight"] = st_bf16({QD, H}, det_values(QD * H, b + 1, 0.15f));
            ts[s + "self_attn.k_proj.weight"] = st_bf16({KD, H}, det_values(KD * H, b + 2, 0.15f));
            ts[s + "self_attn.v_proj.weight"] = st_bf16({KD, H}, det_values(KD * H, b + 3, 0.15f));
            ts[s + "self_attn.gate_proj.weight"] = st_bf16({QD, H}, det_values(QD * H, b + 4, 0.15f));
            ts[s + "self_attn.o_proj.weight"] = st_bf16({H, QD}, det_values(H * QD, b + 5, 0.15f));
            ts[s + "mlp.gate_proj.weight"] = st_bf16({FF, H}, det_values(FF * H, b + 6, 0.15f));
            ts[s + "mlp.up_proj.weight"] = st_bf16({FF, H}, det_values(FF * H, b + 7, 0.15f));
            ts[s + "mlp.down_proj.weight"] = st_bf16({H, FF}, det_values(H * FF, b + 8, 0.15f));
        }
        write_safetensors_file(dir / "model.safetensors", ts);

        assert(hf_folder_arch(dir.string()) == "muse-glimmer");
        assert(is_muse_gguf(dir.string()));
        const GgufFile f = gguf_open(dir.string());
        muse_validate_gguf(f);
        const MuseHparams hp = muse_parse_hparams(f);
        assert(!hp.interleaved_rope);
        assert(hp.n_ctx == 1048576);
        assert(std::fabs(hp.f_norm_rms_eps - 1e-5f) < 1e-10f);
        assert(std::fabs(hp.f_post_norm_eps - 1e-8f) < 1e-12f);
        assert(std::fabs(hp.f_logit_scale - 0.19611613513818404f) < 1e-7f);
        assert(std::fabs(hp.f_final_logit_softcapping - 20.0f) < 1e-6f);
        assert(std::fabs(hp.rope_freq_base_swa - 500000.0f) < 1e-2f);
        assert(hp.rope_freq_base == 0.0f);

        // Verify unfolded output_norm (0.25) vs +1 folded layer norms (1.10, 0.95) and qk_scale (3.87, 1.0).
        auto read_f0 = [&](const std::string & name) {
            const auto raw = f.read(f.tensors.at(name));
            float v = 0.0f;
            std::memcpy(&v, raw.data(), sizeof(v));
            return v;
        };
        assert(std::fabs(read_f0("output_norm.weight") - 0.25f) < 1e-5f);
        assert(std::fabs(read_f0("blk.0.attn_norm.weight") - 1.1f) < 2e-2f);
        assert(std::fabs(read_f0("blk.0.attn_post_norm.weight") - 0.95f) < 2e-2f);
        assert(std::fabs(read_f0("blk.0.attn_q_norm.weight") - 3.87f) < 1e-6f);
        assert(std::fabs(read_f0("blk.0.attn_k_norm.weight") - 1.0f) < 1e-6f);

        MuseCpu cpu(f);
        const auto lg = cpu.step(3);
        assert(lg.size() == V);
        for (float v : lg) {
            assert(std::isfinite(v) && std::fabs(v) < 20.0f);
        }

        // A head stored as an EXL3 trellis is the head, not the token table, and its rows are the vocabulary's: 16 of the 128 of its
        // tile (the 1.5 checkpoints: 202,048 of 202,112). A row count that is not that rounding stays as stored and is refused.
        for (const uint64_t rows : {128u, 256u}) {
            auto kfc = ts;
            kfc.erase("lm_head.weight");
            kfc["lm_head.trellis"] = {"I16", {H / 16, rows / 16, 96}, std::vector<char>(H / 16 * (rows / 16) * 96 * 2, 1)};
            kfc["lm_head.suh"] = {"F16", {H}, std::vector<char>(H * 2, 0)};
            kfc["lm_head.svh"] = {"F16", {rows}, std::vector<char>(rows * 2, 0)};
            kfc["lm_head.mul1"] = {"I32", {1}, std::vector<char>(4, 0)};
            write_safetensors_file(dir / "model.safetensors", kfc);
            const GgufFile k = gguf_open(dir.string());
            const auto & o = k.tensors.at("output.weight");
            if (o.type != GGML_X3) throw std::runtime_error("the stored EXL3 head was not used");  // also in a Release build
            bool taken = true;
            try { muse_validate_gguf(k); } catch (const std::runtime_error &) { taken = false; }
            if (taken != (rows == 128)) throw std::runtime_error("EXL3 head of " + std::to_string(rows) + " rows");
        }
        write_safetensors_file(dir / "model.safetensors", ts);

        // "sliding_window": -1 means no window: fine when every layer has full attention.
        std::string text;
        { std::ifstream in(dir / "config.json"); text.assign(std::istreambuf_iterator<char>(in), {}); }
        text.replace(text.find("2048"), 4, "-1");
        for (size_t at; (at = text.find("\"sliding_attention\",")) != std::string::npos;) text.replace(at, 20, "\"full_attention\",");
        std::ofstream(dir / "config.json") << text;
        const MuseHparams none = muse_parse_hparams(gguf_open(dir.string()));
        assert(none.n_swa == 0 && none.swa_layer_count() == 0);
        const size_t window = text.find("-1", text.find("sliding_window"));
        for (const char * v : {"null", "-2", "-0.5"}) {  // null is no window either; other numbers below 0 are refused
            std::string other = text;
            std::ofstream(dir / "config.json") << other.replace(window, 2, v);
            bool read = true;
            try { read = muse_parse_hparams(gguf_open(dir.string())).n_swa == 0; } catch (const std::runtime_error &) { read = false; }
            if (read != (v[0] == 'n')) throw std::runtime_error(std::string("sliding_window ") + v + (read ? " was read" : " was refused"));  // also in a Release build
        }
    }

    // 10. Meta modelopt NVFP4 MuseGlimmerForConditionalGeneration + DFlash2DraftModel folder mapping:
    //     W4A16_NVFP4 embed_tokens/self_attn/lm_head + W4A4 NVFP4 mlp (.input_scale), quantized ViT
    //     skip when running text-only, GGML_NVFP4G packing, w4a4 KV metadata, and MuseCpu parity.
    {
        namespace fs = std::filesystem;
        const fs::path base = fs::temp_directory_path() / ("tqllm_muse_nvfp4_" + std::to_string(tqllm::os::process_id()));
        const fs::path nv_dir = base / "target_nvfp4";
        const fs::path bf_dir = base / "target_bf16_deq";
        const fs::path df_dir = base / "assistant_nvfp4";
        fs::remove_all(base);
        fs::create_directories(nv_dir);
        fs::create_directories(bf_dir);
        fs::create_directories(df_dir);
        struct Cleanup {
            fs::path p;
            ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
        } cleanup{base};

        auto ue4m3_to_f32 = [](uint8_t b) -> float {
            const uint32_t e = (b >> 3) & 0x0Fu;
            const uint32_t m = b & 0x07u;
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
        auto e2m1_to_f32 = [](uint8_t nib) -> float {
            static const float tab[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                          -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
            return tab[nib & 15u];
        };
        auto add_nvfp4 = [&](std::map<std::string, StTensor> & nv,
                             std::map<std::string, StTensor> * bf,
                             const std::string & mod, uint64_t rows, uint64_t cols,
                             uint32_t seed, float amp, bool w4a4) {
            assert(cols % 128u == 0u);
            const auto vals = det_values(rows * cols, seed, amp);
            float amax = 0.0f;
            for (float v : vals) amax = std::max(amax, std::fabs(v));
            const float g2 = std::max(amax / (448.0f * 6.0f), 1e-6f);
            const uint64_t ng = cols / 16u;
            std::vector<char> qw(size_t(rows * (cols / 2u)), 0);
            std::vector<char> qs(size_t(rows * ng), 0);
            std::vector<float> deq(size_t(rows * cols), 0.0f);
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
                    float * dq = deq.data() + (r * ng + g) * 16u;
                    for (uint64_t j = 0; j < 8u; ++j) {
                        const uint8_t q0 = f32_to_e2m1(src[2u * j] * inv_d);
                        const uint8_t q1 = f32_to_e2m1(src[2u * j + 1u] * inv_d);
                        dst[j] = uint8_t(q0 | (q1 << 4));
                        dq[2u * j] = e2m1_to_f32(q0) * d;
                        dq[2u * j + 1u] = e2m1_to_f32(q1) * d;
                    }
                }
            }
            std::vector<char> g2_bytes(4);
            std::memcpy(g2_bytes.data(), &g2, 4);
            nv[mod + ".weight"] = {"U8", {rows, cols / 2u}, std::move(qw)};
            nv[mod + ".weight_scale"] = {"F8_E4M3", {rows, ng}, std::move(qs)};
            nv[mod + ".weight_scale_2"] = {"F32", w4a4 ? std::vector<uint64_t>{} : std::vector<uint64_t>{1}, g2_bytes};
            if (w4a4) {
                const float isc = 0.05f;
                std::vector<char> isc_bytes(4);
                std::memcpy(isc_bytes.data(), &isc, 4);
                nv[mod + ".input_scale"] = {"F32", {}, std::move(isc_bytes)};
            }
            if (bf) {
                (*bf)[mod + ".weight"] = st_bf16({rows, cols}, deq);
            }
        };

        const uint64_t L = 4, H = 128, NH = 2, NKV = 1, HD = 64, FF = 256, V = 16;
        const uint64_t QD = NH * HD, KD = NKV * HD;
        const char * cfg_json = R"({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 4,
                "vocab_size": 16,
                "max_position_embeddings": 1048576,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "sliding_window": 2048,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "layer_rope_theta": {"sliding_attention": 500000.0, "full_attention": 0},
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0
            }
        })";
        { std::ofstream f1(nv_dir / "config.json"); f1 << cfg_json; }
        { std::ofstream f2(bf_dir / "config.json"); f2 << cfg_json; }

        std::map<std::string, StTensor> nv_ts, bf_ts;
        const std::string P = "model.language_model.";
        add_nvfp4(nv_ts, &bf_ts, P + "embed_tokens", V, H, 21, 0.3f, false);
        nv_ts[P + "norm.weight"] = st_bf16({H}, std::vector<float>(H, 0.25f));
        bf_ts[P + "norm.weight"] = st_bf16({H}, std::vector<float>(H, 0.25f));
        add_nvfp4(nv_ts, &bf_ts, "lm_head", V, H, 22, 0.25f, false);
        // Quantized MXFP8 ViT tensor present in Meta's NVFP4 checkpoint: text-only load must not fail on F8_E4M3 ViT.
        nv_ts["model.vision_tower.encoder.layers.0.mlp.fc1.weight"] = {"F8_E4M3", {32, 32}, std::vector<char>(1024, 0)};
        for (uint64_t l = 0; l < L; ++l) {
            const std::string s = P + "layers." + std::to_string(l) + ".";
            const uint32_t b = 300u + uint32_t(l) * 20u;
            for (const auto & [nm, val] : std::vector<std::pair<std::string, float>>{
                     {"input_layernorm.weight", 0.1f},
                     {"post_attention_layernorm.weight", -0.05f},
                     {"pre_feedforward_layernorm.weight", 0.0f},
                     {"post_feedforward_layernorm.weight", -0.1f}}) {
                nv_ts[s + nm] = st_bf16({H}, std::vector<float>(H, val));
                bf_ts[s + nm] = st_bf16({H}, std::vector<float>(H, val));
            }
            add_nvfp4(nv_ts, &bf_ts, s + "self_attn.q_proj", QD, H, b + 1, 0.12f, false);
            add_nvfp4(nv_ts, &bf_ts, s + "self_attn.k_proj", KD, H, b + 2, 0.12f, false);
            add_nvfp4(nv_ts, &bf_ts, s + "self_attn.v_proj", KD, H, b + 3, 0.12f, false);
            add_nvfp4(nv_ts, &bf_ts, s + "self_attn.gate_proj", QD, H, b + 4, 0.12f, false);
            add_nvfp4(nv_ts, &bf_ts, s + "self_attn.o_proj", H, QD, b + 5, 0.12f, false);
            add_nvfp4(nv_ts, &bf_ts, s + "mlp.gate_proj", FF, H, b + 6, 0.12f, true);
            add_nvfp4(nv_ts, &bf_ts, s + "mlp.up_proj", FF, H, b + 7, 0.12f, true);
            add_nvfp4(nv_ts, &bf_ts, s + "mlp.down_proj", H, FF, b + 8, 0.12f, true);
        }
        write_safetensors_file(nv_dir / "model.safetensors", nv_ts);
        write_safetensors_file(bf_dir / "model.safetensors", bf_ts);

        const GgufFile fnv = gguf_open(nv_dir.string());
        const GgufFile fbf = gguf_open(bf_dir.string());
        muse_validate_gguf(fnv);
        assert(fnv.tensors.at("token_embd.weight").type == GGML_NVFP4G);
        assert(fnv.tensors.at("output.weight").type == GGML_NVFP4G);
        assert(fnv.tensors.at("blk.0.ffn_gate.weight").type == GGML_NVFP4G);
        assert(fnv.tensors.at("blk.0.ffn_down.weight").type == GGML_NVFP4G);
        assert(fnv.tensors.at("blk.0.ffn_down.weight").bytes == H * (FF / 128u) * 76u);
        assert(fnv.kv.count("muse-glimmer.blk.0.ffn_gu_w4a4") == 1u);
        assert(fnv.kv.count("muse-glimmer.blk.0.ffn_down_w4a4") == 1u);
        assert(fnv.kv.count("muse-glimmer.blk.0.attn_qkvg_w4a4") == 0u);
        assert(fnv.kv.count("muse-glimmer.blk.0.attn_o_w4a4") == 0u);

        MuseCpu cpu_nv(fnv);
        MuseCpu cpu_bf(fbf);
        for (uint32_t tok : {1u, 5u, 9u}) {
            const auto l_nv = cpu_nv.step(tok);
            const auto l_bf = cpu_bf.step(tok);
            for (size_t i = 0; i < V; ++i) {
                assert(std::fabs(l_nv[i] - l_bf[i]) < 5e-3f);
            }
        }

        // Also verify DFlash2DraftModel NVFP4-assistant folder mapping -> GGML_NVFP4G.
        {
            {
                std::ofstream cfg(df_dir / "config.json");
                cfg << R"({"architectures":["DFlash2DraftModel"],"hidden_size":128,"intermediate_size":256,)"
                    << R"("num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,)"
                    << R"("rms_norm_eps":1e-5,"vocab_size":16,"sliding_window":128,)"
                    << R"("rope_parameters":{"rope_theta":500000.0},)"
                    << R"("dflash_config":{"block_size":8,"mask_token_id":14,"target_layer_ids":[1,3],)"
                    << R"("conv_kernel_size":2,"conv_group_size":16,"selector_rank":128,"selector_top_k":16}})";
            }
            std::map<std::string, StTensor> df_ts;
            add_nvfp4(df_ts, nullptr, "fc", H, 2u * H, 401, 0.1f, false);
            df_ts["hidden_norm.weight"] = st_bf16({H}, std::vector<float>(H, 1.0f));
            df_ts["norm.weight"] = st_bf16({H}, std::vector<float>(H, 1.0f));
            df_ts["candidate_selector.hidden_projection.weight"] = st_bf16({H, H}, det_values(H * H, 402, 0.05f));
            df_ts["candidate_selector.predecessor_codebook"] = st_bf16({V, H}, det_values(V * H, 403, 0.05f));
            df_ts["candidate_selector.successor_codebook"] = st_bf16({V, H}, det_values(V * H, 404, 0.05f));
            for (uint64_t l = 0; l < 2; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const uint32_t b = 450u + uint32_t(l) * 20u;
                df_ts[p + "input_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, 1.0f));
                df_ts[p + "post_attention_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, 1.0f));
                df_ts[p + "self_attn.q_norm.weight"] = st_bf16({HD}, std::vector<float>(HD, 1.0f));
                df_ts[p + "self_attn.k_norm.weight"] = st_bf16({HD}, std::vector<float>(HD, 1.0f));
                df_ts[p + "attention_conv.base_kernel"] = st_bf16({2, 2, H}, std::vector<float>(4u * H, 0.2f));
                df_ts[p + "mlp_conv.base_kernel"] = st_bf16({2, 2, H}, std::vector<float>(4u * H, 0.2f));
                df_ts[p + "attention_conv.kernel_projection.weight"] = st_bf16({32, H}, det_values(32u * H, b + 1, 0.05f));
                df_ts[p + "mlp_conv.kernel_projection.weight"] = st_bf16({32, H}, det_values(32u * H, b + 2, 0.05f));
                add_nvfp4(df_ts, nullptr, p + "self_attn.q_proj", QD, H, b + 3, 0.1f, false);
                add_nvfp4(df_ts, nullptr, p + "self_attn.k_proj", KD, H, b + 4, 0.1f, false);
                add_nvfp4(df_ts, nullptr, p + "self_attn.v_proj", KD, H, b + 5, 0.1f, false);
                add_nvfp4(df_ts, nullptr, p + "self_attn.o_proj", H, QD, b + 6, 0.1f, false);
                add_nvfp4(df_ts, nullptr, p + "mlp.gate_proj", FF, H, b + 7, 0.1f, false);
                add_nvfp4(df_ts, nullptr, p + "mlp.up_proj", FF, H, b + 8, 0.1f, false);
                add_nvfp4(df_ts, nullptr, p + "mlp.down_proj", H, FF, b + 9, 0.1f, false);
            }
            write_safetensors_file(df_dir / "model.safetensors", df_ts);
            const GgufFile fdf = gguf_open(df_dir.string());
            assert(fdf.tensors.at("fc.weight").type == GGML_NVFP4G);
            assert(fdf.tensors.at("blk.0.attn_q.weight").type == GGML_NVFP4G);
            assert(fdf.tensors.at("blk.0.ffn_down.weight").type == GGML_NVFP4G);
        }
    }

    // Exact-column batch cap selection and per-slot draft cap math.
    {
        assert(muse_dominant_exact_cols({}) == 64);
        assert(muse_dominant_exact_cols({{0, 8}, {1024, 0}, {1024, -4}}) == 64);
        assert(muse_dominant_exact_cols({{100, 16}, {100, 16}}) == 16);
        assert(muse_dominant_exact_cols({{900, 16}, {100, 64}}) == 16);
        assert(muse_dominant_exact_cols({{900, 64}, {100, 16}}) == 64);
        assert(muse_dominant_exact_cols({{100, 32}, {50, 16}, {40, 64}}) == 32);
        assert(muse_dominant_exact_cols({{100, 8}}) == 8);
        assert(muse_dominant_exact_cols({{100, 128}}) == 64);
        assert(muse_dominant_exact_cols({{100, 16}, {100, 64}}) == 16);

        assert(muse_batch_want_cap(1, 1, 16) == 15);
        assert(muse_batch_want_cap(4, 0, 16) == 15);
        assert(muse_batch_want_cap(2, 2, 16) == 7);
        assert(muse_batch_want_cap(3, 3, 16) == 4);
        assert(muse_batch_want_cap(4, 4, 16) == 3);
        assert(muse_batch_want_cap(4, 1, 16) == 12);
        assert(muse_batch_want_cap(5, 5, 16) == 2);
        assert(muse_batch_want_cap(8, 8, 16) == 1);
        assert(muse_batch_want_cap(16, 16, 16) == 0);
        assert(muse_batch_want_cap(32, 32, 16) == 0);
        assert(muse_batch_want_cap(4, 4, 32) == 7);
        assert(muse_batch_want_cap(4, 4, 64) == 15);
        assert(muse_batch_want_cap(8, 8, 64) == 7);
        assert(muse_batch_want_cap(16, 16, 64) == 3);
        assert(muse_batch_want_cap(32, 32, 64) == 1);
        assert(muse_batch_want_cap(64, 64, 64) == 0);

        for (int cap : {8, 16, 32, 64}) {
            for (int live = 2; live <= 32; ++live) {
                for (int drafting = 1; drafting <= live; ++drafting) {
                    const int w = muse_batch_want_cap(live, drafting, cap, 15);
                    if (live <= cap) {
                        assert(live + drafting * w <= std::min(cap, 64));
                    } else {
                        assert(w == 0);
                    }
                }
            }
        }
    }

    // Token-embedding host placement rules (#358): runtime checks (active even in Release/-DNDEBUG).
    {
        auto req = [](bool ok, const char * msg) {
            if (!ok) {
                std::fprintf(stderr, "FAIL [muse_arch]: %s\n", msg);
                std::exit(1);
            }
        };
        req(muse_has_native_embed_type(GGML_Q8_0) && std::strcmp(muse_embed_type_name(GGML_Q8_0), "Q8_0") == 0,
            "Q8_0 native embed type + name");
        req(muse_has_native_embed_type(GGML_BF16) && std::strcmp(muse_embed_type_name(GGML_BF16), "BF16") == 0,
            "BF16 native embed type + name");
        req(muse_has_native_embed_type(GGML_Q6_K) && muse_has_native_embed_type(GGML_TQ3_4S) &&
                muse_has_native_embed_type(GGML_FQ4) && muse_has_native_embed_type(GGML_NVFP4G),
            "additional native embed types");
        req(!muse_has_native_embed_type(GGML_F32) && !muse_has_native_embed_type(GGML_F16) &&
                std::strcmp(muse_embed_type_name(GGML_F32), "other") == 0,
            "non-native embed types");

        const uint64_t GiB = 1024ull * 1024ull * 1024ull;
        const uint64_t embd_q8 = 1400ull * 1024ull * 1024ull;
        const uint64_t embd_bf16 = 2700ull * 1024ull * 1024ull;

        req(!muse_should_embed_on_host(1, false, true, 0u, 20u * GiB, 12u * GiB),
            "zero-size embedding never offloads");
        req(muse_should_embed_on_host(1, false, true, embd_q8, 10u * GiB, 24u * GiB),
            "explicit on forces host RAM on discrete GPU");
        req(muse_should_embed_on_host(1, true, true, embd_bf16, 20u * GiB, 112u * GiB),
            "explicit on forces host RAM on unified memory");
        req(!muse_should_embed_on_host(0, false, true, embd_q8, 18u * GiB, 16u * GiB),
            "explicit off keeps embeddings in VRAM when tight");
        req(!muse_should_embed_on_host(-1, false, true, embd_q8, 20u * GiB, 24u * GiB) &&
                !muse_should_embed_on_host(-1, false, true, embd_q8, 16u * GiB, 16u * GiB),
            "auto stays in VRAM with headroom");
        req(muse_should_embed_on_host(-1, false, true, embd_q8, 17u * GiB, 16u * GiB) &&
                muse_should_embed_on_host(-1, false, true, embd_bf16, 15u * GiB, 12u * GiB),
            "auto offloads to RAM on tight 12/16 GB discrete cards");
        req(!muse_should_embed_on_host(-1, true, true, embd_bf16, 120u * GiB, 112u * GiB) &&
                !muse_should_embed_on_host(-1, false, false, embd_q8, 18u * GiB, 16u * GiB),
            "auto skips integrated GPUs and non-mappable devices");

        // --qsa-from: the indexers are part of the need. 16 GB card, 256K context, Q4 K/V, drafter: dense attention fits
        // with the embedding table in VRAM, sparse attention only without it (direct picks attention omits gather copies).
        const uint64_t MiB = 1024ull * 1024ull, free16 = 15850u * MiB, dense_need = 15600u * MiB;
        const uint64_t qsa = muse_qsa_plan_bytes(13u, 262144u, 16, 4095);
        const uint64_t qsa_64k = muse_qsa_plan_bytes(13u, 65536u, 16, 4095);
        req(qsa > 530u * MiB && qsa < 545u * MiB, "QSA indexers at 256K need ~538 MiB (0.53 GiB) without gather copy");
        req(qsa_64k > 170u * MiB && qsa_64k < 180u * MiB, "QSA indexers at 64K need ~175 MiB without gather copy");
        req(qsa - muse_qsa_plan_bytes(13u, 262144u, 16, 0) == 16ull * 4095ull * 5ull,
            "QSA width term accounts only for picks positions (4B) + valid mask (1B)");
        req(qsa - muse_qsa_plan_bytes(13u, 262144u, 0, 4095) == 16ull * ((262144ull / 4ull) * 4ull + 4095ull * 5ull),
            "QSA verify_rows term scales with selection scratch only");
        req(!muse_should_embed_on_host(-1, false, true, embd_q8, dense_need, free16) &&
                muse_should_embed_on_host(-1, false, true, embd_q8, dense_need + qsa, free16),
            "auto moves the embedding table to RAM when the QSA indexers do not fit beside it");

        // Single-GPU vs auto `--split layer` decision with VMM (>64K) full-context guard.
        uint64_t est = 0u;
        // 1) <= 64K (need_full == need_init): stays on 1 GPU when VRAM fits, or when RAM offload fits on discrete GPU.
        req(muse_fits_vram_with_embed_host(-1, false, true, embd_q8, 16u * GiB, 16u * GiB, 16u * GiB, &est) &&
                est == 16u * GiB,
            "fits_vram: <=64K fits with embeddings in VRAM");
        req(muse_fits_vram_with_embed_host(-1, false, true, embd_q8, 17u * GiB, 17u * GiB, 16u * GiB, &est) &&
                est == (17u * GiB - embd_q8),
            "fits_vram: <=64K auto avoids split via host RAM");
        req(!muse_fits_vram_with_embed_host(0, false, true, embd_q8, 17u * GiB, 17u * GiB, 16u * GiB, &est) &&
                est == 17u * GiB,
            "fits_vram: <=64K explicit off splits when tight");
        req(!muse_fits_vram_with_embed_host(-1, true, true, embd_q8, 17u * GiB, 17u * GiB, 16u * GiB, &est) &&
                !muse_fits_vram_with_embed_host(1, false, false, embd_q8, 17u * GiB, 17u * GiB, 16u * GiB, &est) &&
                !muse_fits_vram_with_embed_host(1, false, true, 0u, 17u * GiB, 17u * GiB, 16u * GiB, &est),
            "fits_vram: integrated/non-mappable/zero-embed cannot avoid split");

        // 2) > 64K (need_full > need_init): offloading embeddings to RAM only avoids a split when the full context fits.
        // Initial 64K without embeddings fits (20 - 2.7 = 17.3 <= 19 GiB), but full context without embeddings does not
        // (24 - 2.7 = 21.3 > 19 GiB) -> must split across GPUs as before (for both auto and explicit on).
        req(!muse_fits_vram_with_embed_host(-1, false, true, embd_bf16, 20u * GiB, 24u * GiB, 19u * GiB, &est) &&
                est == (24u * GiB - embd_bf16) && est > 19u * GiB,
            "fits_vram: >64K auto splits when full context exceeds single GPU without embeddings");
        req(!muse_fits_vram_with_embed_host(1, false, true, embd_bf16, 20u * GiB, 24u * GiB, 19u * GiB, &est) &&
                est == (24u * GiB - embd_bf16),
            "fits_vram: >64K explicit on also splits when full context exceeds single GPU");

        // 3) > 64K where the full context DOES fit without embeddings (21 - 2.7 = 18.3 <= 19 GiB) -> avoids split.
        req(muse_fits_vram_with_embed_host(-1, false, true, embd_bf16, 20u * GiB, 21u * GiB, 19u * GiB, &est) &&
                est == (21u * GiB - embd_bf16) &&
                muse_fits_vram_with_embed_host(1, false, true, embd_bf16, 20u * GiB, 21u * GiB, 19u * GiB),
            "fits_vram: >64K stays on 1 GPU when full context fits without embeddings");
        req(!muse_fits_vram_with_embed_host(0, false, true, embd_bf16, 20u * GiB, 21u * GiB, 19u * GiB) &&
                !muse_fits_vram_with_embed_host(-1, true, true, embd_bf16, 20u * GiB, 21u * GiB, 19u * GiB),
            "fits_vram: >64K splits when embed-host is off or GPU is integrated");

        // 4) Monotonicity: if initial budget already fits with embeddings in VRAM, off/auto/on all stay on 1 GPU.
        req(muse_fits_vram_with_embed_host(0, false, true, embd_q8, 20u * GiB, 24u * GiB, 21u * GiB) &&
                muse_fits_vram_with_embed_host(-1, false, true, embd_q8, 20u * GiB, 24u * GiB, 21u * GiB) &&
                muse_fits_vram_with_embed_host(1, false, true, embd_q8, 20u * GiB, 24u * GiB, 21u * GiB),
            "fits_vram: monotonic across off/auto/on when initial VRAM budget already fits");

        // --mmproj with -md. Measured, RTX 5060 Ti 16 GB (15,817 MiB free), Muse-Glimmer-1.5-30B-TQX_M, context 65536: with the
        // drafter in, 3 MiB were left after the first chat and every later request failed. File 14,222,073,120 bytes, word table
        // 1.10 GB of it, K/V 1.0 GB, drafter file 1,560,539,584 bytes and its buffers, 4,096-token image 1.26 GB.
        const uint64_t table = 1100000000u, body = 14222073120u - table + 1000000000u + kMuseWorkBytes;
        const uint64_t drafter = 1560539584u + 512u * MiB, image = 1257000000u, card16 = 15817u * MiB, card24 = 23600u * MiB;
        const auto plan = [&](int mode, bool on_host, uint64_t md, uint64_t im, uint64_t free) {
            return muse_plan_images(mode, false, true, on_host, table, body, md, im, free);
        };
        req(!plan(-1, true, drafter, image, card16).drafter && plan(-1, true, drafter, image, card16).embed_on_host,
            "images: 16 GB starts without the drafter, the word table stays in RAM");
        req(body + image <= card16, "images: without the drafter the model and the largest image fit in 16 GB");
        req(plan(-1, true, drafter, 0u, card16).drafter && plan(-1, true, drafter, 0u, card16).embed_on_host &&
                plan(-1, false, drafter, 0u, card16).drafter && !plan(-1, false, drafter, 0u, card16).embed_on_host,
            "images: without --mmproj nothing changes");
        req(plan(-1, false, drafter, image, card24).drafter && !plan(-1, false, drafter, image, card24).embed_on_host,
            "images: 24 GB keeps the drafter and the word table on the card");
        const uint64_t tight = body + drafter + image;  // all but the word table
        req(plan(-1, false, drafter, image, tight).drafter && plan(-1, false, drafter, image, tight).embed_on_host &&
                !plan(-1, false, drafter, image, tight - 1u).drafter,
            "images: the word table goes to RAM before the drafter is left out");
        req(!plan(0, false, drafter, image, tight).drafter && !plan(0, false, drafter, image, tight).embed_on_host,
            "images: --embed-host off is kept, so the drafter goes");
        req(!plan(-1, false, 0u, image, card16).drafter && !plan(-1, false, 0u, image, card16).embed_on_host,
            "images: without a drafter nothing changes");

        // Muse CUDA exact-mode policy (#388).
        const uint64_t kv_5g = 5u * GiB, kv_3g = 3u * GiB;
        const auto on_fit = muse_resolve_exact_policy(true, false, -1, -1, true, true, true, kv_5g, 12);
        req(!on_fit.allow_i8_prefill && !on_fit.allow_fp8_prefill && !on_fit.allow_nvf4_dyn_a4 &&
                !on_fit.allow_f16acc_gemm && !on_fit.allow_lossy_tp_transport &&
                !on_fit.auto_kv_q4 && !on_fit.warn_auto_kv_q4,
            "exact on with VMM BF16 disables approx prefill GEMMs and lossy TP transport and keeps BF16 KV");
        const auto on_i8 = muse_resolve_exact_policy(true, false, 1, 0, true, true, true, kv_5g, 12);
        req(on_i8.allow_i8_prefill && !on_i8.allow_fp8_prefill && !on_i8.allow_nvf4_dyn_a4 &&
                !on_i8.allow_f16acc_gemm && !on_i8.allow_lossy_tp_transport,
            "exact on with --prefill-int8 on enables INT8 while keeping other approx paths off");
        const auto on_fp8 = muse_resolve_exact_policy(true, false, 0, 1, true, true, true, kv_5g, 12);
        req(!on_fp8.allow_i8_prefill && on_fp8.allow_fp8_prefill && !on_fp8.allow_nvf4_dyn_a4,
            "exact on with --prefill-fp8 on enables FP8 while keeping INT8 and dyn-A4 off");
        const auto on_q4 = muse_resolve_exact_policy(true, false, -1, -1, true, false, true, kv_5g, 8);
        req(!on_q4.allow_i8_prefill && !on_q4.allow_fp8_prefill && !on_q4.allow_nvf4_dyn_a4 &&
                !on_q4.allow_f16acc_gemm && !on_q4.allow_lossy_tp_transport &&
                on_q4.auto_kv_q4 && on_q4.warn_auto_kv_q4,
            "exact on warns when memory forces Q4-g32 global KV");
        const auto on_small_kv = muse_resolve_exact_policy(true, false, -1, -1, true, false, true, kv_3g, 8);
        req(!on_small_kv.auto_kv_q4 && !on_small_kv.warn_auto_kv_q4,
            "exact on keeps BF16 KV when global KV <= 4 GiB");
        const auto off_auto = muse_resolve_exact_policy(false, false, -1, -1, true, false, true, kv_5g, 8);
        req(off_auto.allow_i8_prefill && off_auto.allow_fp8_prefill && off_auto.allow_nvf4_dyn_a4 &&
                off_auto.allow_f16acc_gemm && off_auto.allow_lossy_tp_transport &&
                off_auto.auto_kv_q4 && !off_auto.warn_auto_kv_q4,
            "exact off auto enables fast prefill GEMMs, lossy TP transport, and silent auto Q4-g32 KV");
        const auto off_q4 = muse_resolve_exact_policy(false, false, -1, 0, true, false, true, kv_5g, 8);
        req(off_q4.allow_i8_prefill && !off_q4.allow_fp8_prefill && off_q4.allow_nvf4_dyn_a4 &&
                off_q4.allow_f16acc_gemm && off_q4.allow_lossy_tp_transport &&
                off_q4.auto_kv_q4 && !off_q4.warn_auto_kv_q4,
            "exact off with --prefill-fp8 off disables FP8 while keeping INT8 and other fast paths");
        const auto off_no_i8 = muse_resolve_exact_policy(false, false, 0, -1, true, false, true, kv_5g, 8);
        req(!off_no_i8.allow_i8_prefill && off_no_i8.allow_fp8_prefill,
            "exact off with --prefill-int8 off disables INT8 while keeping FP8 auto on");
        const auto strict_fit = muse_resolve_exact_policy(true, true, -1, -1, true, true, true, kv_5g, 12);
        req(!strict_fit.auto_kv_q4 && !strict_fit.warn_auto_kv_q4 && !strict_fit.allow_i8_prefill &&
                !strict_fit.allow_lossy_tp_transport,
            "exact strict loads cleanly when VMM BF16 fits");
        const auto strict_explicit = muse_resolve_exact_policy(true, true, -1, -1, false, false, true, kv_5g, 8);
        req(!strict_explicit.auto_kv_q4 && !strict_explicit.warn_auto_kv_q4,
            "exact strict ignores auto-KV check when kv format is explicit");
        const auto strict_sm70 = muse_resolve_exact_policy(true, true, -1, -1, true, false, true, kv_5g, 7);
        req(!strict_sm70.auto_kv_q4, "exact strict keeps BF16 KV on sm_70");
        bool threw = false;
        try {
            (void) muse_resolve_exact_policy(true, true, -1, -1, true, false, true, kv_5g, 8);
        } catch (const std::invalid_argument & e) {
            threw = std::string(e.what()).find("--exact strict") != std::string::npos;
        }
        req(threw, "exact strict throws when memory forces Q4-g32 global KV");
        bool threw_bad_combo = false;
        try {
            (void) muse_resolve_exact_policy(false, true, -1, -1, true, true, true, kv_3g, 12);
        } catch (const std::invalid_argument & e) {
            threw_bad_combo = std::string(e.what()).find("exact=true") != std::string::npos;
        }
        req(threw_bad_combo, "exact_strict=true with exact=false throws invalid_argument");

        // Per-GPU global BF16 KV sharding for multi-GPU auto Q4-g32 / --exact strict decisions.
        const uint64_t kv_65g = (13ull * GiB) / 2ull;  // 6.5 GiB total (e.g. --np 4 --context 131072)
        const uint64_t kv_tp_393k = (39ull * GiB) / 8ull;  // 4.875 GiB total (e.g. TP=2 --context 393216)
        req(muse_per_gpu_global_kv_bytes(kv_65g, 1) == kv_65g, "1-GPU KV bytes unsharded");
        req(muse_per_gpu_global_kv_bytes(kv_65g, 2) <= (4u * GiB), "2-GPU layer-split 6.5 GiB -> 3.25 GiB/GPU");
        req(muse_per_gpu_global_kv_bytes(kv_tp_393k, 2) <= (4u * GiB), "TP=2 4.875 GiB -> 2.44 GiB/GPU");
        req(!muse_resolve_exact_policy(true, true, -1, -1, true, false, true,
                                       muse_per_gpu_global_kv_bytes(kv_65g, 2), 8).auto_kv_q4,
            "exact strict allows 2x 24 GiB split when per-GPU global KV <= 4 GiB");
        req(muse_per_gpu_global_kv_bytes(kv_65g, 2, {10u, 3u}, 13u) == 5u * GiB,
            "asymmetric explicit split_at uses worst rank global layer count");
        bool threw_asym = false;
        try {
            (void) muse_resolve_exact_policy(true, true, -1, -1, true, false, true,
                                             muse_per_gpu_global_kv_bytes(kv_65g, 2, {10u, 3u}, 13u), 8);
        } catch (const std::invalid_argument &) {
            threw_asym = true;
        }
        req(threw_asym, "exact strict refuses asymmetric split where worst rank exceeds 4 GiB");
    }

    // 11. Ora exllamav3/ Muse-Glimmer layout: K=4 rotated embed_tokens.trellis + .signs,
    //     0-D .mul1 markers, padded EXL3 lm_head trimmed to vocab, and mixed K=1.5..3.0 layers.
    {
        namespace fs = std::filesystem;
        auto req = [](bool ok, const char * msg) {
            if (!ok) throw std::runtime_error(msg);
        };
        auto make_f16_vec = [](uint64_t n, uint32_t seed, bool signs_only) {
            std::vector<char> out(size_t(n) * 2u);
            for (uint64_t i = 0; i < n; ++i) {
                const uint32_t h = uint32_t(i * 2654435761u + seed * 40503u);
                uint16_t bits = 0x3c00u;  // 1.0 in F16
                if (signs_only) {
                    bits = (h & 1u) ? 0xbc00u : 0x3c00u;  // -1.0 or +1.0
                } else if (h & 1u) {
                    bits = 0xbc00u;
                }
                std::memcpy(out.data() + size_t(i) * 2u, &bits, 2);
            }
            return out;
        };
        auto make_bytes = [](uint64_t n, uint32_t seed) {
            std::vector<char> out(static_cast<size_t>(n));
            uint32_t x = seed * 747796405u + 2891336453u;
            for (uint64_t i = 0; i < n; ++i) {
                x = x * 1664525u + 1013904223u;
                out[static_cast<size_t>(i)] = char((x >> 16) & 0xffu);
            }
            return out;
        };
        auto make_rot_trellis = [&](uint64_t rows, uint64_t groups, uint32_t seed) {
            constexpr uint64_t kWords = 65u;  // K=4: 1 F16 scale word + 64 payload words
            std::vector<char> out = make_bytes(rows * groups * kWords * 2u, seed);
            const uint16_t scale_half = 0x3800u;  // 0.5 in F16
            for (uint64_t r = 0; r < rows; ++r) {
                for (uint64_t g = 0; g < groups; ++g) {
                    std::memcpy(out.data() + ((r * groups + g) * kWords) * 2u, &scale_half, 2);
                }
            }
            return out;
        };
        auto add_exl3_mod = [&](std::map<std::string, StTensor> & ts, const std::string & mod,
                                uint64_t rows, uint64_t cols, uint64_t words, uint32_t seed) {
            ts[mod + ".trellis"] = {"I16", {cols / 16u, rows / 16u, words},
                                    make_bytes((cols / 16u) * (rows / 16u) * words * 2u, seed)};
            ts[mod + ".suh"] = {"F16", {cols}, make_f16_vec(cols, seed + 1u, false)};
            ts[mod + ".svh"] = {"F16", {rows}, make_f16_vec(rows, seed + 2u, false)};
            ts[mod + ".mul1"] = {"I32", {}, std::vector<char>(4, 0)};
        };

        // 11a. Full model.language_model.* prefix with ONLY embed_tokens.trellis + .signs (no .weight).
        const fs::path dir_a = fs::temp_directory_path() / ("tqllm_muse_ora_exl3_a_" + std::to_string(tqllm::os::process_id()));
        fs::remove_all(dir_a);
        fs::create_directories(dir_a);
        struct Cleanup {
            fs::path p;
            ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
        } cleanup_a{dir_a};

        const uint64_t H = 384, NH = 3, NKV = 1, HD = 128, QD = NH * HD, KD = NKV * HD, FF = 384, V = 200, V_PAD = 256;
        const uint64_t G = (H + 255u) / 256u;  // 2 groups of 256 trimmed to 384
        const uint64_t ROW_W = G * (1u + 16u * 4u);  // K=4 -> 130 int16 per row
        {
            std::ofstream cfg(dir_a / "config.json");
            cfg << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{)"
                << R"("num_hidden_layers":1,"vocab_size":200,"max_position_embeddings":4096,)"
                << R"("hidden_size":384,"intermediate_size":384,"num_attention_heads":3,)"
                << R"("num_key_value_heads":1,"head_dim":128,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,)"
                << R"("sliding_window":2048,"layer_types":["sliding_attention"],)"
                << R"("layer_rope_theta":[500000.0],"qk_scale_factor":3.87,)"
                << R"("output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}})";
        }
        std::map<std::string, StTensor> ts_a;
        const std::string P = "model.language_model.";
        const std::vector<char> emb_tr = make_rot_trellis(V, G, 101u);
        const std::vector<char> emb_sg = make_f16_vec(G * 256u, 102u, true);
        ts_a[P + "embed_tokens.trellis"] = {"I16", {V, ROW_W}, emb_tr};
        ts_a[P + "embed_tokens.signs"] = {"F16", {G, 256u}, emb_sg};
        ts_a[P + "norm.weight"] = st_bf16({H}, std::vector<float>(H, 1.0f));
        add_exl3_mod(ts_a, "lm_head", V_PAD, H, 32u, 200u);
        const std::string s0 = P + "layers.0.";
        ts_a[s0 + "input_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, 0.0f));
        ts_a[s0 + "post_attention_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, 0.0f));
        ts_a[s0 + "pre_feedforward_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, 0.0f));
        ts_a[s0 + "post_feedforward_layernorm.weight"] = st_bf16({H}, std::vector<float>(H, 0.0f));
        add_exl3_mod(ts_a, s0 + "self_attn.q_proj", QD, H, 24u, 210u);
        add_exl3_mod(ts_a, s0 + "self_attn.k_proj", KD, H, 24u, 220u);
        add_exl3_mod(ts_a, s0 + "self_attn.v_proj", KD, H, 48u, 230u);
        add_exl3_mod(ts_a, s0 + "self_attn.gate_proj", QD, H, 24u, 240u);
        add_exl3_mod(ts_a, s0 + "self_attn.o_proj", H, QD, 32u, 250u);
        add_exl3_mod(ts_a, s0 + "mlp.gate_proj", FF, H, 24u, 260u);
        add_exl3_mod(ts_a, s0 + "mlp.up_proj", FF, H, 40u, 270u);
        add_exl3_mod(ts_a, s0 + "mlp.down_proj", H, FF, 32u, 280u);
        write_safetensors_file(dir_a / "model.safetensors", ts_a);

        const GgufFile fa = gguf_open(dir_a.string());
        muse_validate_gguf(fa);
        const auto & emb_t = fa.tensors.at("token_embd.weight");
        req(emb_t.type == GGML_F32 && emb_t.ne == std::vector<uint64_t>({H, V}) && bool(emb_t.gather),
            "Ora exllamav3 token_embd.weight is F32 [384,200] with gather");
        const std::vector<uint64_t> want = {0u, 3u, 199u};
        std::vector<float> got(want.size() * size_t(H), 0.0f);
        emb_t.gather(want, got.data());
        std::vector<float> exp_row(size_t(H), 0.0f);
        for (size_t i = 0; i < want.size(); ++i) {
            const uint16_t * row_tr = reinterpret_cast<const uint16_t *>(emb_tr.data()) + want[i] * ROW_W;
            const uint16_t * sg = reinterpret_cast<const uint16_t *>(emb_sg.data());
            for (uint64_t g = 0; g < G; ++g) {
                float grp[256];
                x3dec::rotated_row(row_tr + g * 65u, sg + g * 256u, grp, 4);
                const uint64_t keep = std::min<uint64_t>(256u, H - g * 256u);
                std::memcpy(exp_row.data() + g * 256u, grp, size_t(keep) * sizeof(float));
            }
            for (uint64_t c = 0; c < H; ++c) {
                req(std::memcmp(&got[i * size_t(H) + size_t(c)], &exp_row[size_t(c)], sizeof(float)) == 0,
                    "Ora exllamav3 gathered embed row matches rotated_row bit-for-bit");
            }
        }
        const auto & out_t = fa.tensors.at("output.weight");
        req(out_t.type == GGML_X3 && out_t.ne == std::vector<uint64_t>({H, V}),
            "Ora exllamav3 lm_head is GGML_X3 trimmed from 256 to 200");
        for (const char * name : {
                 "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_gate.weight",
                 "blk.0.attn_output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"}) {
            req(fa.tensors.at(name).type == GGML_X3, "Ora exllamav3 layer projection is GGML_X3");
        }

        // 11b. Short model.* prefix with embed_tokens.trellis + plain BF16 layers/head.
        const fs::path dir_b = fs::temp_directory_path() / ("tqllm_muse_ora_exl3_b_" + std::to_string(tqllm::os::process_id()));
        fs::remove_all(dir_b);
        fs::create_directories(dir_b);
        Cleanup cleanup_b{dir_b};

        const uint64_t Hb = 16, NHb = 2, NKVb = 1, HDb = 8, QDb = NHb * HDb, KDb = NKVb * HDb, FFb = 24, Vb = 16;
        {
            std::ofstream cfg(dir_b / "config.json");
            cfg << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{)"
                << R"("num_hidden_layers":1,"vocab_size":16,"max_position_embeddings":256,)"
                << R"("hidden_size":16,"intermediate_size":24,"num_attention_heads":2,)"
                << R"("num_key_value_heads":1,"head_dim":8,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,)"
                << R"("sliding_window":2048,"layer_types":["sliding_attention"],)"
                << R"("layer_rope_theta":[500000.0],"qk_scale_factor":3.87,)"
                << R"("output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}})";
        }
        std::map<std::string, StTensor> ts_b;
        const std::string Pb = "model.";
        ts_b[Pb + "embed_tokens.trellis"] = {"I16", {Vb, 65u}, make_rot_trellis(Vb, 1u, 301u)};
        ts_b[Pb + "embed_tokens.signs"] = {"F16", {1u, 256u}, make_f16_vec(256u, 302u, true)};
        ts_b[Pb + "norm.weight"] = st_bf16({Hb}, std::vector<float>(Hb, 0.25f));
        ts_b["lm_head.weight"] = st_bf16({Vb, Hb}, det_values(Vb * Hb, 303u, 0.25f));
        const std::string sb0 = Pb + "layers.0.";
        ts_b[sb0 + "input_layernorm.weight"] = st_bf16({Hb}, std::vector<float>(Hb, 0.1f));
        ts_b[sb0 + "post_attention_layernorm.weight"] = st_bf16({Hb}, std::vector<float>(Hb, -0.05f));
        ts_b[sb0 + "pre_feedforward_layernorm.weight"] = st_bf16({Hb}, std::vector<float>(Hb, 0.0f));
        ts_b[sb0 + "post_feedforward_layernorm.weight"] = st_bf16({Hb}, std::vector<float>(Hb, -0.1f));
        ts_b[sb0 + "self_attn.q_proj.weight"] = st_bf16({QDb, Hb}, det_values(QDb * Hb, 311u, 0.15f));
        ts_b[sb0 + "self_attn.k_proj.weight"] = st_bf16({KDb, Hb}, det_values(KDb * Hb, 312u, 0.15f));
        ts_b[sb0 + "self_attn.v_proj.weight"] = st_bf16({KDb, Hb}, det_values(KDb * Hb, 313u, 0.15f));
        ts_b[sb0 + "self_attn.gate_proj.weight"] = st_bf16({QDb, Hb}, det_values(QDb * Hb, 314u, 0.15f));
        ts_b[sb0 + "self_attn.o_proj.weight"] = st_bf16({Hb, QDb}, det_values(Hb * QDb, 315u, 0.15f));
        ts_b[sb0 + "mlp.gate_proj.weight"] = st_bf16({FFb, Hb}, det_values(FFb * Hb, 316u, 0.15f));
        ts_b[sb0 + "mlp.up_proj.weight"] = st_bf16({FFb, Hb}, det_values(FFb * Hb, 317u, 0.15f));
        ts_b[sb0 + "mlp.down_proj.weight"] = st_bf16({Hb, FFb}, det_values(Hb * FFb, 318u, 0.15f));
        write_safetensors_file(dir_b / "model.safetensors", ts_b);

        const GgufFile fb = gguf_open(dir_b.string());
        muse_validate_gguf(fb);
        MuseCpu cpub(fb);
        const auto lgb = cpub.step(3);
        req(lgb.size() == Vb, "short model. prefix rotated embed_tokens produces 16 logits");
        for (float v : lgb) {
            req(std::isfinite(v) && std::fabs(v) < 20.0f, "short model. prefix rotated embed_tokens logit within softcap");
        }

        // 11c. Tied rotated embed_tokens (no lm_head.*): output.weight built as BF16 from token_embd.weight.
        const fs::path dir_c = fs::temp_directory_path() / ("tqllm_muse_ora_exl3_c_" + std::to_string(tqllm::os::process_id()));
        fs::remove_all(dir_c);
        fs::create_directories(dir_c);
        Cleanup cleanup_c{dir_c};
        std::filesystem::copy_file(dir_b / "config.json", dir_c / "config.json");
        std::map<std::string, StTensor> ts_c = ts_b;
        ts_c.erase("lm_head.weight");
        write_safetensors_file(dir_c / "model.safetensors", ts_c);

        const GgufFile fc = gguf_open(dir_c.string());
        muse_validate_gguf(fc);
        const auto & emb_c = fc.tensors.at("token_embd.weight");
        const auto & out_c = fc.tensors.at("output.weight");
        req(out_c.type == GGML_BF16 && out_c.ne == std::vector<uint64_t>({Hb, Vb}),
            "tied rotated embed_tokens builds BF16 output.weight with matching shape");
        const std::vector<char> out_raw = fc.read(out_c);
        req(out_raw.size() == size_t(Vb * Hb * 2u), "tied BF16 output.weight byte size matches");
        std::vector<uint64_t> all_ids(static_cast<size_t>(Vb));
        for (uint64_t r = 0; r < Vb; ++r) all_ids[static_cast<size_t>(r)] = r;
        std::vector<float> emb_f32(static_cast<size_t>(Vb * Hb));
        emb_c.gather(all_ids, emb_f32.data());
        for (size_t i = 0; i < emb_f32.size(); ++i) {
            const uint16_t want = hf_to_bf16(emb_f32[i]);
            uint16_t got = 0;
            std::memcpy(&got, out_raw.data() + i * 2u, 2);
            req(got == want, "tied BF16 output.weight matches hf_to_bf16 of gathered token_embd.weight");
        }
        MuseCpu cpuc(fc);
        const auto lgc = cpuc.step(3);
        req(lgc.size() == Vb, "tied rotated embed_tokens produces 16 logits");
        for (float v : lgc) {
            req(std::isfinite(v) && std::fabs(v) < 20.0f, "tied rotated embed_tokens logit within softcap");
        }
    }

    std::printf("test-muse-arch: ALL PASS\n");
    return 0;
}
