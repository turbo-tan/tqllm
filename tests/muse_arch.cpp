#include "muse_arch.hpp"
#include "muse_cpu.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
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
        assert(muse_required_tensors(hp, false).size() == 3u + 62u * 22u);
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

    std::printf("test-muse-arch: ALL PASS\n");
    return 0;
}
