#include "gemma4_arch.hpp"

#include <cassert>
#include <cstdio>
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

void add_dummy_tensor(GgufFile & f, const std::string & name, std::vector<uint64_t> ne) {
    GgufTensor t;
    t.type = GGML_BF16;
    t.ne = std::move(ne);
    f.tensors[name] = std::move(t);
}

GgufFile make_synthetic_gemma4(
    uint32_t n_layer,
    uint32_t n_kv_shared,
    uint32_t swa_period,
    uint32_t n_embd_per_layer,
    uint32_t n_expert,
    uint32_t n_ff_exp,
    bool double_wide_mlp = false,
    bool per_layer_kv_heads = false
) {
    GgufFile f;
    f.kv["general.architecture"] = str_val("gemma4");
    f.kv["gemma4.block_count"] = num_val(n_layer);
    f.kv["gemma4.vocab_size"] = num_val(262144);
    f.kv["gemma4.embedding_length"] = num_val(2048);
    f.kv["gemma4.attention.head_count"] = num_val(8);

    std::vector<double> pat(n_layer, 0.0);
    for (uint32_t i = 0; i < n_layer; ++i) {
        pat[i] = ((i + 1) % swa_period != 0) ? 1.0 : 0.0;
    }
    f.kv["gemma4.attention.sliding_window_pattern"] = arr_val(pat);

    if (per_layer_kv_heads) {
        std::vector<double> kv_heads(n_layer, 0.0);
        for (uint32_t i = 0; i < n_layer; ++i) {
            kv_heads[i] = (pat[i] != 0.0) ? 4.0 : 2.0;
        }
        f.kv["gemma4.attention.head_count_kv"] = arr_val(kv_heads);
    } else {
        f.kv["gemma4.attention.head_count_kv"] = num_val(2);
    }

    if (double_wide_mlp) {
        const uint32_t kv_from_start = n_layer - n_kv_shared;
        std::vector<double> ff_arr(n_layer, 0.0);
        for (uint32_t i = 0; i < n_layer; ++i) {
            ff_arr[i] = (i < kv_from_start) ? 6144.0 : 12288.0;
        }
        f.kv["gemma4.feed_forward_length"] = arr_val(ff_arr);
    } else {
        f.kv["gemma4.feed_forward_length"] = num_val(6144);
    }

    f.kv["gemma4.attention.key_length"] = num_val(512);
    f.kv["gemma4.attention.value_length"] = num_val(512);
    f.kv["gemma4.attention.key_length_swa"] = num_val(256);
    f.kv["gemma4.attention.value_length_swa"] = num_val(256);
    f.kv["gemma4.attention.sliding_window"] = num_val(512);
    f.kv["gemma4.attention.shared_kv_layers"] = num_val(n_kv_shared);
    f.kv["gemma4.attention.layer_norm_rms_epsilon"] = num_val(1e-6);
    f.kv["gemma4.embedding_length_per_layer_input"] = num_val(n_embd_per_layer);
    f.kv["gemma4.expert_count"] = num_val(n_expert);
    f.kv["gemma4.expert_used_count"] = num_val(n_expert > 0 ? 8 : 0);
    f.kv["gemma4.expert_feed_forward_length"] = num_val(n_ff_exp);
    f.kv["gemma4.rope.freq_base"] = num_val(1000000.0);
    f.kv["gemma4.rope.freq_base_swa"] = num_val(10000.0);
    f.kv["gemma4.final_logit_softcapping"] = num_val(30.0);

    Gemma4Hparams hp = gemma4_parse_hparams(f);
    for (const auto & name : gemma4_required_tensors(hp)) {
        add_dummy_tensor(f, name, {1, 1});
    }
    return f;
}

template <typename Fn>
void expect_throws(Fn && fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    // 1. E2B: 35 layers, PLE=256, 20 shared KV layers, period 5, double-wide MLP
    {
        GgufFile e2b = make_synthetic_gemma4(35, 20, 5, 256, 0, 0, true, false);
        gemma4_validate_gguf(e2b);
        Gemma4Hparams hp = gemma4_parse_hparams(e2b);
        assert(hp.variant == Gemma4Variant::E2B);
        assert(hp.has_ple());
        assert(!hp.has_moe());
        assert(hp.has_global_layers());
        assert(hp.n_layer_kv_from_start == 15);
        assert(hp.n_kv_swa_layers() == 12);
        assert(hp.n_kv_global_layers() == 3);
        assert(hp.has_kv(14));
        assert(!hp.has_kv(15));
        assert(hp.is_swa(0) && !hp.is_swa(4) && hp.is_swa(34) == false);
        assert(hp.head_dim_k(0) == 256);
        assert(hp.head_dim_k(4) == 512);
        assert(hp.ff_dim(14) == 6144);
        assert(hp.ff_dim(15) == 12288);
        assert(hp.kv_source_layer(15) == 13);
        assert(hp.kv_source_layer(34) == 14);
        assert(hp.uses_proportional_rope(4));
        assert(!hp.uses_proportional_rope(0));
    }

    // 2. E4B: 42 layers, PLE=256, 18 shared KV layers, period 6
    {
        GgufFile e4b = make_synthetic_gemma4(42, 18, 6, 256, 0, 0);
        gemma4_validate_gguf(e4b);
        Gemma4Hparams hp = gemma4_parse_hparams(e4b);
        assert(hp.variant == Gemma4Variant::E4B);
        assert(hp.has_ple());
        assert(hp.n_layer_kv_from_start == 24);
        assert(hp.n_kv_swa_layers() == 20);
        assert(hp.n_kv_global_layers() == 4);
        assert(hp.kv_source_layer(41) == 23);
    }

    // 3. 26B-A4B MoE: 30 layers, 128 experts, per-layer KV heads, no PLE
    {
        GgufFile moe = make_synthetic_gemma4(30, 0, 6, 0, 128, 704, false, true);
        gemma4_validate_gguf(moe);
        Gemma4Hparams hp = gemma4_parse_hparams(moe);
        assert(hp.variant == Gemma4Variant::MoE26B_A4B);
        assert(!hp.has_ple());
        assert(hp.has_moe());
        assert(hp.n_expert == 128);
        assert(hp.n_ff_exp == 704);
        assert(hp.head_count_kv(0) == 4);
        assert(hp.head_count_kv(5) == 2);
    }

    // 4. 31B Dense: 60 layers, dense, per-layer KV heads, no PLE
    {
        GgufFile d31 = make_synthetic_gemma4(60, 0, 6, 0, 0, 0, false, true);
        gemma4_validate_gguf(d31);
        Gemma4Hparams hp = gemma4_parse_hparams(d31);
        assert(hp.variant == Gemma4Variant::Dense31B);
        assert(hp.n_kv_swa_layers() == 50);
        assert(hp.n_kv_global_layers() == 10);
    }

    // 5. Missing required tensor rejected
    {
        GgufFile bad = make_synthetic_gemma4(35, 20, 5, 256, 0, 0);
        bad.tensors.erase("per_layer_token_embd.weight");
        expect_throws([&]() { gemma4_validate_gguf(bad); });
    }

    // 6. Invalid metadata rejected (non-divisible KV heads, inconsistent MoE)
    {
        GgufFile bad_kv = make_synthetic_gemma4(35, 20, 5, 256, 0, 0);
        bad_kv.kv["gemma4.attention.head_count_kv"] = num_val(3);
        expect_throws([&]() { (void) gemma4_parse_hparams(bad_kv); });

        GgufFile bad_moe = make_synthetic_gemma4(30, 0, 6, 0, 128, 704);
        bad_moe.kv["gemma4.expert_used_count"] = num_val(256);
        expect_throws([&]() { (void) gemma4_parse_hparams(bad_moe); });
    }

    // 7. gemma4_build_swa_min_pos_table: hi <= lo, skipped vs non-skipped, out-of-range, zero-layer
    {
        const auto empty = gemma4_build_swa_min_pos_table(0, {0, 1}, 0, 12);
        assert(empty.empty());

        const auto eq = gemma4_build_swa_min_pos_table(4, {0, 2}, 12, 12);
        assert(eq == (std::vector<int32_t>{0, 0, 0, 0}));

        const auto rev = gemma4_build_swa_min_pos_table(4, {0, 2}, 16, 12);
        assert(rev == (std::vector<int32_t>{0, 0, 0, 0}));

        const auto mixed = gemma4_build_swa_min_pos_table(6, {0, 2, 2, 4, 99}, 0, 12);
        assert(mixed == (std::vector<int32_t>{12, 0, 12, 0, 12, 0}));

        const auto nonzero_lo = gemma4_build_swa_min_pos_table(4, {1, 3}, 4, 20);
        assert(nonzero_lo == (std::vector<int32_t>{0, 20, 0, 20}));
    }

    std::printf("test-gemma4-arch: ALL PASS\n");
    return 0;
}
