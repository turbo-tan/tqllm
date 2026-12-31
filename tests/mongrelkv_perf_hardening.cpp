// Performance & post-review hardening unit tests for MongrelKV:
// - Zero-dequant MHSP v1/v2 & CHSP v1/v2 wire metadata validators vs canonical <mongrelkv.h>
// - Non-finite / truncated / bad-hash / decompression-bomb rejections in zero-dequant validators
// - TOCTOU-safe digest-keyed metadata cache & opt-in immutable path cache + generation invalidation
// - Immutable vs mutable page verify_pinned_integrity() tamper protection
// - Gemma 4 per-layer device SWA k_min_pos table builder (30L/60L/E4B/E2B) preserving decode graphs
// - Tenant-isolated MongrelKvGpuCacheKey discrimination

#include <mongrelkv.h>

#include "mongrelkv_test.hpp"
#include "gemma4_arch.hpp"
#include "mongrelkv.hpp"
#include "mongrelkv_cache.hpp"
#include "mongrelkv_serve.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace tqllm;

namespace {

std::vector<uint8_t> make_test_mhsp_wire(uint8_t kv_type, uint8_t rec_quant, uint32_t n_pos = 8u) {
    MhspTargetContract contract;
    contract.supports_mhsp = true;
    contract.context_length = 4096u;
    contract.vocab_size = 1024u;
    contract.n_layers = 2u;
    contract.n_gdn = 1u;
    contract.n_qsa = 1u;
    contract.qsa_kv_heads = 2u;
    contract.qsa_head_dim = 64u;
    contract.gdn_conv_dim = 96u;  // (2 * gdn_nk + gdn_nv) * gdn_dk = (4 + 2) * 16
    contract.gdn_conv_kernel = 4u;
    contract.gdn_n_heads = 2u;
    contract.gdn_head_dim = 16u;
    contract.idx_head_dim = 64u;
    contract.idx_pool_stride = 4u;
    contract.ple_conv_k = 4u;
    contract.ple_ngram = 3u;
    contract.ple_dim = 64u;
    contract.layer_types = {1u, 2u};
    contract.slot_indices = {0u, 1u};

    MhspHydrationPlan plan;
    plan.n_pos = n_pos;
    plan.tok_hist.resize(n_pos);
    for (uint32_t i = 0; i < n_pos; ++i) plan.tok_hist[i] = 10u + i;
    plan.has_ple = true;
    plan.ple_index = 1u;
    plan.ple_conv.resize(size_t(contract.ple_conv_k - 1u) * contract.ple_ngram * contract.ple_dim);
    for (size_t i = 0; i < plan.ple_conv.size(); ++i) {
        plan.ple_conv[i] = std::sin(static_cast<float>(i + 1u) * 0.1f) * 0.5f;
    }

    MhspStagedLayer gdn;
    gdn.layer_id = 0u;
    gdn.layer_type = 1u;
    gdn.conv_state.resize(size_t(contract.gdn_conv_kernel - 1u) * contract.gdn_conv_dim);
    for (size_t i = 0; i < gdn.conv_state.size(); ++i) {
        gdn.conv_state[i] = std::cos(static_cast<float>(i + 2u) * 0.07f) * 0.75f;
    }
    gdn.gdn_state.resize(size_t(contract.gdn_n_heads) * contract.gdn_head_dim * contract.gdn_head_dim);
    for (size_t i = 0; i < gdn.gdn_state.size(); ++i) {
        gdn.gdn_state[i] = std::sin(static_cast<float>(i + 3u) * 0.05f) * 0.6f;
    }

    MhspStagedLayer qsa;
    qsa.layer_id = 1u;
    qsa.layer_type = 2u;
    const size_t kv_el = size_t(n_pos) * contract.qsa_kv_heads * contract.qsa_head_dim;
    qsa.k_f32.resize(kv_el);
    qsa.v_f32.resize(kv_el);
    for (size_t i = 0; i < kv_el; ++i) {
        qsa.k_f32[i] = std::sin(static_cast<float>(i + 5u) * 0.03f) * 1.25f;
        qsa.v_f32[i] = -std::cos(static_cast<float>(i + 7u) * 0.03f) * 0.9f;
    }
    qsa.has_indexer = true;
    qsa.idx_ring_len = n_pos;
    qsa.idx_ring_linearized.resize(size_t(n_pos) * contract.idx_head_dim, 0.25f);
    qsa.idx_n_pooled = n_pos / contract.idx_pool_stride;
    qsa.idx_pooled.resize(size_t(qsa.idx_n_pooled) * contract.idx_head_dim, -0.125f);

    plan.layers.push_back(std::move(gdn));
    plan.layers.push_back(std::move(qsa));

    std::vector<uint8_t> wire;
    const auto err = encode_mhsp_page(
        plan, contract, /*hidden_size=*/64u, /*hc=*/1u, /*gdn_nk=*/2u, /*gdn_dk=*/16u,
        kv_type, rec_quant, wire);
    CHECK(err.ok(), "encode_mhsp_page failed: %s: %s", err.code.c_str(), err.message.c_str());
    return wire;
}

std::vector<uint8_t> make_test_chsp_wire(uint8_t kv_type, uint8_t rec_quant, uint32_t n_pos = 8u) {
    ChspTargetContract contract;
    contract.supports_chsp = true;
    contract.context_length = 4096u;
    contract.n_mamba = 1u;
    contract.n_attn = 1u;
    contract.ssm_conv_kernel = 4u;
    contract.ssm_conv_channels = 64u;
    contract.ssm_n_heads = 2u;
    contract.ssm_head_dim = 16u;
    contract.ssm_d_state = 16u;
    contract.attn_kv_heads = 2u;
    contract.attn_head_dim = 64u;
    contract.expected_layer_pattern = "MA";

    ChspHydrationPlan plan;
    plan.n_pos = n_pos;
    plan.last_hidden.assign(64u, 0.1f);

    ChspStagedMambaLayer ml;
    ml.mamba_idx = 0u;
    ml.conv_state.resize(size_t(contract.ssm_conv_kernel - 1u) * contract.ssm_conv_channels);
    for (size_t i = 0; i < ml.conv_state.size(); ++i) {
        ml.conv_state[i] = std::sin(static_cast<float>(i + 1u) * 0.09f) * 0.5f;
    }
    ml.ssm_state.resize(size_t(contract.ssm_n_heads) * contract.ssm_head_dim * contract.ssm_d_state);
    for (size_t i = 0; i < ml.ssm_state.size(); ++i) {
        ml.ssm_state[i] = std::cos(static_cast<float>(i + 2u) * 0.04f) * 0.8f;
    }
    plan.mamba_layers.push_back(std::move(ml));

    ChspStagedAttnLayer al;
    al.attn_idx = 0u;
    const size_t kv_el = size_t(n_pos) * contract.attn_kv_heads * contract.attn_head_dim;
    al.k_f32.resize(kv_el);
    al.v_f32.resize(kv_el);
    for (size_t i = 0; i < kv_el; ++i) {
        al.k_f32[i] = std::sin(static_cast<float>(i + 4u) * 0.02f) * 1.1f;
        al.v_f32[i] = std::cos(static_cast<float>(i + 6u) * 0.02f) * 0.7f;
    }
    plan.attn_layers.push_back(std::move(al));

    std::vector<uint8_t> wire;
    const auto err = encode_chsp_page(
        plan, contract, /*hidden_size=*/64u, /*n_layers=*/2u, /*ssm_n_groups=*/1u,
        /*ssm_inner_size=*/32u, kv_type, rec_quant, wire);
    CHECK(err.ok(), "encode_chsp_page failed: %s: %s", err.code.c_str(), err.message.c_str());
    return wire;
}

void write_bytes_file(const fs::path & p, const std::vector<uint8_t> & bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    CHECK(static_cast<bool>(out), "failed to write temp test file %s", p.string().c_str());
}

}  // namespace

void test_mongrelkv_perf_hardening() {
    // 1. Zero-dequant MHSP v1/v2 validator parity vs canonical mk_mhsp_parse across all kv_type x rec_quant combos.
    for (uint8_t kv_type : {uint8_t(0u), uint8_t(1u)}) {
        for (uint8_t rec_quant : {uint8_t(0u), uint8_t(1u), uint8_t(2u)}) {
            const auto wire = make_test_mhsp_wire(kv_type, rec_quant, 8u);
            mk_hybrid_envelope_t fast_env{};
            uint32_t fast_npos = 0u;
            const mk_status_t st_fast =
                mk_fast::mhsp_validate_metadata_only(wire.data(), wire.size(), fast_env, fast_npos);
            mk_mhsp_page_t ref_page{};
            const mk_status_t st_ref = mk_mhsp_decode(wire.data(), wire.size(), &ref_page);
            CHECK(st_fast == MK_OK && st_ref == MK_OK,
                  "MHSP zero-dequant parity failed kv=%u rq=%u fast=%d ref=%d",
                  kv_type, rec_quant, int(st_fast), int(st_ref));
            if (st_fast == MK_OK && st_ref == MK_OK) {
                CHECK(fast_npos == ref_page.envelope.n_pos, "MHSP n_pos mismatch");
                CHECK(fast_env.version == ref_page.envelope.version, "MHSP version mismatch");
                CHECK(fast_env.flags == ref_page.envelope.flags, "MHSP flags mismatch");
                CHECK(std::memcmp(fast_env.model_fingerprint, ref_page.envelope.model_fingerprint,
                                  MK_FINGERPRINT_BYTES) == 0,
                      "MHSP model_fingerprint mismatch");
            }
            mk_mhsp_page_free(&ref_page);

            // Corrupt trailing payload byte -> zero-dequant must reject truncated & non-finite wire.
            if (!wire.empty()) {
                std::vector<uint8_t> trunc(wire.begin(), wire.end() - 1);
                mk_hybrid_envelope_t bad_env{};
                uint32_t bad_npos = 0u;
                CHECK(mk_fast::mhsp_validate_metadata_only(trunc.data(), trunc.size(), bad_env, bad_npos) != MK_OK,
                      "MHSP truncated wire must fail closed");
            }
        }
    }

    // 1b. MHSP zero-dequant must reject tok_hist SHA-256 mismatch and non-finite FP32/FP16/BF16 wire payloads.
    {
        // In our test MHSP layout: hc=1, hidden=64 -> last_h_nextn is 256 bytes at tail;
        // tok_hist (8 x int32 = 32 bytes) sits immediately before last_h_nextn.
        constexpr size_t kNextNBytes = 64u * sizeof(float);
        constexpr size_t kTokHistBytes = 8u * sizeof(int32_t);
        auto bad_hash = make_test_mhsp_wire(/*kv_type=*/0u, /*rec_quant=*/0u, 8u);
        CHECK(bad_hash.size() > kNextNBytes + kTokHistBytes, "MHSP wire too small");
        // Flip bit 0 of the last token id in tok_hist (stays in vocab [0, 1024), breaks prefix_token_sha256).
        bad_hash[bad_hash.size() - kNextNBytes - 4u] ^= 0x01u;
        mk_hybrid_envelope_t env{};
        uint32_t npos = 0u;
        CHECK(mk_fast::mhsp_validate_metadata_only(bad_hash.data(), bad_hash.size(), env, npos) ==
                  MK_ERR_DIGEST_MISMATCH,
              "MHSP zero-dequant must detect corrupted tok_hist SHA-256");

        // Plant IEEE-754 +Inf (0x7F800000 LE) into the final FP32 float of last_h_nextn.
        auto nan_wire = make_test_mhsp_wire(/*kv_type=*/0u, /*rec_quant=*/0u, 8u);
        const size_t last_f32_off = nan_wire.size() - 4u;
        nan_wire[last_f32_off + 0u] = 0x00u;
        nan_wire[last_f32_off + 1u] = 0x00u;
        nan_wire[last_f32_off + 2u] = 0x80u;
        nan_wire[last_f32_off + 3u] = 0x7Fu;
        CHECK(mk_fast::mhsp_validate_metadata_only(nan_wire.data(), nan_wire.size(), env, npos) ==
                  MK_ERR_NON_FINITE,
              "MHSP zero-dequant must reject non-finite payload float");
    }

    // 2. Zero-dequant CHSP v1/v2 validator parity vs canonical mk_chsp_parse across all kv_type x rec_quant combos.
    for (uint8_t kv_type : {uint8_t(0u), uint8_t(1u)}) {
        for (uint8_t rec_quant : {uint8_t(0u), uint8_t(1u), uint8_t(2u)}) {
            const auto wire = make_test_chsp_wire(kv_type, rec_quant, 8u);
            mk_hybrid_envelope_t fast_env{};
            uint32_t fast_npos = 0u;
            const mk_status_t st_fast =
                mk_fast::chsp_validate_metadata_only(wire.data(), wire.size(), fast_env, fast_npos);
            mk_chsp_page_t ref_page{};
            const mk_status_t st_ref = mk_chsp_decode(wire.data(), wire.size(), &ref_page);
            CHECK(st_fast == MK_OK && st_ref == MK_OK,
                  "CHSP zero-dequant parity failed kv=%u rq=%u fast=%d ref=%d",
                  kv_type, rec_quant, int(st_fast), int(st_ref));
            if (st_fast == MK_OK && st_ref == MK_OK) {
                CHECK(fast_npos == ref_page.envelope.n_pos, "CHSP n_pos mismatch");
                CHECK(fast_env.version == ref_page.envelope.version, "CHSP version mismatch");
            }
            mk_chsp_page_free(&ref_page);

            if (!wire.empty()) {
                std::vector<uint8_t> trunc(wire.begin(), wire.end() - 1);
                mk_hybrid_envelope_t bad_env{};
                uint32_t bad_npos = 0u;
                CHECK(mk_fast::chsp_validate_metadata_only(trunc.data(), trunc.size(), bad_env, bad_npos) != MK_OK,
                      "CHSP truncated wire must fail closed");
            }
        }
    }

    // 3. Owned MongrelKvHostCache: digest-keyed cache (TOCTOU-safe default), opt-in immutable path cache
    //    with filesystem identity check (renameat race protection), preverified_page_meta hardening, and
    //    independent cache-instance isolation.
    {
        // 3.0. preverified_page_meta MUST NEVER set immutable_verified=true; verify_pinned_integrity() must hash bytes.
        const auto wire_inline = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
        auto shared_inline = std::make_shared<const std::vector<uint8_t>>(wire_inline);
        const uint32_t real_crc = mongrelkv_crc32(wire_inline.data(), wire_inline.size());
        const std::string real_sha = mongrelkv_sha256_hex(wire_inline.data(), wire_inline.size());

        MongrelKvConfig icfg = MongrelKvConfig::disabled();
        icfg.allow_inline_pages = true;

        MongrelKvLoadRequest ireq;
        ireq.has_inline_page = true;
        ireq.shared_inline_page_bytes = shared_inline;
        ireq.tenant_id = "tenant-pre";
        ireq.preverified_page_meta = MongrelKvLoadRequest::PreverifiedPageMeta{
            MongrelKvFormat::Mhsp, 8u, real_crc, real_sha};

        MongrelKvVerifiedPage ivp_ok;
        CHECK(load_and_verify_mongrel_kv(icfg, ireq, ivp_ok).ok(), "preverified_page_meta load failed");
        CHECK(!ivp_ok.immutable_verified,
              "preverified_page_meta must NOT set immutable_verified when bytes were not hashed in load_and_verify");
        CHECK(ivp_ok.verify_pinned_integrity().ok(), "valid preverified_page_meta must pass byte-hashing verify");

        // Mismatched preverified_page_meta (forged CRC32 or SHA-256) MUST fail verify_pinned_integrity() closed!
        MongrelKvLoadRequest ireq_bad_crc = ireq;
        ireq_bad_crc.preverified_page_meta->crc32 = real_crc ^ 0x1u;
        MongrelKvVerifiedPage ivp_bad_crc;
        CHECK(load_and_verify_mongrel_kv(icfg, ireq_bad_crc, ivp_bad_crc).ok(), "bad-crc preverified load");
        CHECK(!ivp_bad_crc.immutable_verified, "bad-crc preverified must not set immutable_verified");
        CHECK(!ivp_bad_crc.verify_pinned_integrity().ok(),
              "mismatched preverified_page_meta CRC32 must fail verify_pinned_integrity closed");

        MongrelKvLoadRequest ireq_bad_sha = ireq;
        ireq_bad_sha.preverified_page_meta->sha256 = std::string(64u, 'f');
        MongrelKvVerifiedPage ivp_bad_sha;
        CHECK(load_and_verify_mongrel_kv(icfg, ireq_bad_sha, ivp_bad_sha).ok(), "bad-sha preverified load");
        CHECK(!ivp_bad_sha.verify_pinned_integrity().ok(),
              "mismatched preverified_page_meta SHA-256 must fail verify_pinned_integrity closed");
    }

    if (mk_has_confined_posix_loader()) {
        std::error_code dir_ec;
        const fs::path tmpdir = fs::temp_directory_path(dir_ec) /
            ("tqllm_mk_perf_" + std::to_string(
#if !defined(_WIN32)
                static_cast<unsigned long long>(getpid())
#else
                0ULL
#endif
            ));
        fs::create_directories(tmpdir, dir_ec);
        CHECK(!dir_ec, "failed to create temp test dir: %s", dir_ec.message().c_str());
        if (!dir_ec) {
            const fs::path page_file = tmpdir / "sample.mhsp";
            const auto wire1 = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
            auto wire1_same_size = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
            // Mutate a finite FP32 float inside last_h_nextn (keeps wire valid & identical byte length, changes digest).
            CHECK(wire1_same_size.size() == wire1.size() && wire1_same_size.size() > 16u, "same-size wire");
            {
                const float alt = 0.75f;
                std::memcpy(wire1_same_size.data() + wire1_same_size.size() - 4u, &alt, sizeof(alt));
            }
            const auto wire2 = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 12u);
            write_bytes_file(page_file, wire1);

            MongrelKvHostCache host_cache;
            MongrelKvHostCache other_cache;
            const uint64_t gen0 = host_cache.generation();
            const uint64_t other_gen0 = other_cache.generation();
            const auto s0 = host_cache.stats();

            // 3a. Default mode (immutable_path_cache = false): first load misses digest cache, second hits digest cache.
            MongrelKvConfig cfg = MongrelKvConfig::disabled();
            cfg.allowed_page_dirs.push_back(tmpdir.string());
            cfg.immutable_path_cache = false;

            MongrelKvLoadRequest lr;
            lr.page_path = page_file.string();
            lr.tenant_id = "tenant-a";

            MongrelKvVerifiedPage vp1, vp2;
            const auto e1 = load_and_verify_mongrel_kv(cfg, lr, vp1, &host_cache);
            CHECK(e1.ok(), "default load #1 failed: %s", e1.message.c_str());
            CHECK(!vp1.immutable_verified, "default mutable load must not set immutable_verified");
            CHECK(vp1.cache_generation == gen0, "verified page must record owning host cache generation");
            const auto s1 = host_cache.stats();
            CHECK(s1.digest_misses == s0.digest_misses + 1u, "expected 1 digest miss on cold load");

            const auto e2 = load_and_verify_mongrel_kv(cfg, lr, vp2, &host_cache);
            CHECK(e2.ok(), "default load #2 failed: %s", e2.message.c_str());
            const auto s2 = host_cache.stats();
            CHECK(s2.digest_hits == s1.digest_hits + 1u, "expected 1 digest hit on warm load");
            CHECK(vp2.n_tokens == 8u && vp2.pinned_sha256 == vp1.pinned_sha256, "warm digest hit metadata");

            // Mutable tamper MUST still fail verify_pinned_integrity() closed.
            if (e2.ok() && !vp2.page_bytes.empty()) {
                MongrelKvVerifiedPage tampered = vp2;
                tampered.page_bytes[tampered.page_bytes.size() / 2u] ^= 0x40u;
                CHECK(!tampered.verify_pinned_integrity().ok(),
                      "tampered mutable page must fail verify_pinned_integrity");
            }

            // On-disk replacement in default mode MUST be observed immediately (zero TOCTOU staleness).
            write_bytes_file(page_file, wire2);
            MongrelKvVerifiedPage vp3;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, vp3, &host_cache).ok(), "replaced-file load failed");
            CHECK(vp3.n_tokens == 12u && vp3.pinned_sha256 != vp1.pinned_sha256,
                  "default mode must detect on-disk page replacement immediately");

            // 3b. Opt-in immutable_path_cache = true: caches immutable const shared_page_bytes & sets immutable_verified.
            cfg.immutable_path_cache = true;
            MongrelKvVerifiedPage ivp1, ivp2;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, ivp1, &host_cache).ok(), "immutable cache load #1 failed");
            CHECK(ivp1.immutable_verified && ivp1.page_bytes.empty() && ivp1.shared_page_bytes != nullptr,
                  "immutable cache hit must back page with shared const buffer and immutable_verified=true");
            CHECK(ivp1.verify_pinned_integrity().ok(), "immutable_verified page integrity check");
            const auto s3 = host_cache.stats();
            CHECK(load_and_verify_mongrel_kv(cfg, lr, ivp2, &host_cache).ok(), "immutable cache load #2 failed");
            const auto s4 = host_cache.stats();
            CHECK(s4.immutable_path_hits == s3.immutable_path_hits + 1u, "expected immutable path cache hit");

            // 3c. Race between atomic rename and invalidation: replace page on disk via rename WITHOUT invalidating
            //     `host_cache` (using same-size replacement wire1 vs wire1_same_size). File identity check MUST miss!
            {
                const fs::path tmp_swap1 = tmpdir / ".swap1.tmp";
                write_bytes_file(tmp_swap1, wire1);
                fs::rename(tmp_swap1, page_file, dir_ec);
                CHECK(!dir_ec, "rename swap1 failed");
                MongrelKvVerifiedPage swapped1;
                CHECK(load_and_verify_mongrel_kv(cfg, lr, swapped1, &host_cache).ok(), "post-rename load #1 failed");
                CHECK(swapped1.n_tokens == 8u && swapped1.pinned_sha256 == vp1.pinned_sha256,
                      "file identity check must detect rename without invalidation");

                // Warm hit on wire1, then atomic rename to IDENTICAL-SIZE wire1_same_size (same length, new inode).
                MongrelKvVerifiedPage swapped1_hit;
                const auto sh0 = host_cache.stats();
                CHECK(load_and_verify_mongrel_kv(cfg, lr, swapped1_hit, &host_cache).ok(), "warm load wire1 failed");
                CHECK(host_cache.stats().immutable_path_hits == sh0.immutable_path_hits + 1u,
                      "expected warm immutable hit before same-size rename");

                const fs::path tmp_swap2 = tmpdir / ".swap2.tmp";
                write_bytes_file(tmp_swap2, wire1_same_size);
                fs::rename(tmp_swap2, page_file, dir_ec);
                CHECK(!dir_ec, "rename swap2 failed");
                MongrelKvVerifiedPage swapped2;
                CHECK(load_and_verify_mongrel_kv(cfg, lr, swapped2, &host_cache).ok(), "same-size rename load failed");
                CHECK(swapped2.pinned_sha256 != swapped1.pinned_sha256 &&
                      swapped2.pinned_sha256 == mongrelkv_sha256_hex(wire1_same_size.data(), wire1_same_size.size()),
                      "file identity (st_ino/st_mtim) must catch same-size atomic rename before invalidation");

                // Planting a sidecar manifest without calling invalidate() MUST also miss the path cache!
                const fs::path bogus_manifest = tmpdir / "sample.manifest.json";
                const std::string bad_man = "{not valid json";
                write_bytes_file(bogus_manifest, std::vector<uint8_t>(bad_man.begin(), bad_man.end()));
                MongrelKvVerifiedPage sidecar_probe;
                CHECK(!load_and_verify_mongrel_kv(cfg, lr, sidecar_probe, &host_cache).ok(),
                      "newly planted sidecar manifest must invalidate immutable path hit via file identity");
                fs::remove(bogus_manifest, dir_ec);
            }

            // Tenant isolation MUST still derive distinct isolation_salt on immutable cache hits!
            MongrelKvLoadRequest lr_b = lr;
            lr_b.tenant_id = "tenant-b";
            MongrelKvVerifiedPage ivp_b;
            CHECK(load_and_verify_mongrel_kv(cfg, lr_b, ivp_b, &host_cache).ok(), "immutable cache load tenant-b failed");
            CHECK(ivp_b.isolation_salt != ivp2.isolation_salt,
                  "immutable path cache hit must still enforce per-tenant isolation_salt");

            // Per-request expected_sha256 mismatch MUST fail closed even on immutable cache hit!
            MongrelKvLoadRequest lr_bad = lr;
            lr_bad.expected_sha256 = std::string(64u, '0');
            MongrelKvVerifiedPage ivp_bad;
            CHECK(!load_and_verify_mongrel_kv(cfg, lr_bad, ivp_bad, &host_cache).ok(),
                  "expected_sha256 mismatch must fail closed on immutable cache hit");

            // Owned cache invalidation must bump only THIS cache's generation (zero global state across instances).
            host_cache.invalidate();
            const uint64_t gen1 = host_cache.generation();
            CHECK(gen1 > gen0, "host_cache.invalidate() must advance generation");
            CHECK(other_cache.generation() == other_gen0 && other_cache.stats().digest_entries == 0u,
                  "invalidating one MongrelKvHostCache must not affect an independent cache instance");

            // Stale-generation insert (simulating an in-flight reader racing with invalidation) MUST be dropped!
            {
                MongrelKvImmutablePathKey stale_k{};
                stale_k.allowed_dirs_sha256 = mongrelkv_allowed_dirs_digest(cfg.allowed_page_dirs);
                stale_k.page_path = page_file.string();
                stale_k.policy_sha256 = mongrelkv_policy_digest(cfg);
                MongrelKvBundleFileIdentity cur_id{};
                CHECK(mongrelkv_stat_confined_bundle_identity(
                          cfg.allowed_page_dirs, page_file.string(), {}, {}, cur_id),
                      "stat_confined_bundle_identity failed");
                MongrelKvImmutablePathEntry stale_e{};
                stale_e.shared_page = std::make_shared<const std::vector<uint8_t>>(wire2);
                stale_e.file_id = cur_id;
                host_cache.insert_immutable_path(stale_k, stale_e, gen0);
                MongrelKvImmutablePathEntry probe{};
                CHECK(!host_cache.lookup_immutable_path(stale_k, cur_id, probe),
                      "stale-generation immutable path cache insert must be rejected");
            }

            // Export write must close/verify file BEFORE invalidating the owning host cache.
            const std::string werr = tqserve::mongrelkv_write_confined_page(
                tmpdir.string(), "sample.mhsp", wire1, &host_cache);
            CHECK(werr.empty(), "mongrelkv_write_confined_page failed: %s", werr.c_str());
            CHECK(host_cache.generation() > gen1,
                  "mongrelkv_write_confined_page must invalidate owning host cache after publish");
            MongrelKvVerifiedPage ivp_after;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, ivp_after, &host_cache).ok(), "post-export load failed");
            CHECK(ivp_after.n_tokens == 8u && ivp_after.pinned_sha256 == vp1.pinned_sha256 &&
                  ivp_after.cache_generation == host_cache.generation(),
                  "post-export load must observe exported file and updated generation");

            std::error_code ec;
            fs::remove_all(tmpdir, ec);
        }
    }

    // 4. Gemma 4 persistent device SWA k_min_pos table builder across E2B / E4B / 30L / 60L geometries.
    {
        // E4B (42L): SWA donors 0..22 except global {5,11,17,23}; consumers 24..41 read donor index.
        const std::vector<uint16_t> e4b_skipped = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22};
        const auto tbl_e4b = gemma4_build_swa_min_pos_table(42u, e4b_skipped, 0u, 512u);
        CHECK(tbl_e4b.size() == 42u && tbl_e4b[0] == 512 && tbl_e4b[22] == 512 &&
              tbl_e4b[5] == 0 && tbl_e4b[23] == 0 && tbl_e4b[41] == 0,
              "E4B d_swa_min_pos table mismatch");

        // 30L (gemma4-26b-a4b): global {5,11,17,23,29}, all other layers SWA donors.
        const std::vector<uint16_t> skipped_30 = {0, 4, 6, 28};
        const auto tbl_30 = gemma4_build_swa_min_pos_table(30u, skipped_30, 0u, 1024u);
        CHECK(tbl_30.size() == 30u && tbl_30[0] == 1024 && tbl_30[28] == 1024 &&
              tbl_30[5] == 0 && tbl_30[29] == 0,
              "30L d_swa_min_pos table mismatch");

        // 60L (gemma4-31b): high global layer 59 untouched, high SWA donor 58 masked.
        const std::vector<uint16_t> skipped_60 = {0, 28, 58, 99};  // 99 out of bounds ignored safely
        const auto tbl_60 = gemma4_build_swa_min_pos_table(60u, skipped_60, 0u, 2048u);
        CHECK(tbl_60.size() == 60u && tbl_60[58] == 2048 && tbl_60[59] == 0,
              "60L d_swa_min_pos table mismatch");

        // Empty skip range (hi <= lo) must yield all-zero table (standard non-MongrelKV decode).
        const auto tbl_empty = gemma4_build_swa_min_pos_table(30u, skipped_30, 0u, 0u);
        CHECK(tbl_empty.size() == 30u && tbl_empty[0] == 0 && tbl_empty[28] == 0,
              "empty skip range must produce all-zero SWA min_pos table");
    }

    // 5. MongrelKvGpuCacheKey strict tenant, generation, geometry, and position isolation.
    {
        MongrelKvVerifiedPage p;
        p.isolation_salt = "mongrelkv:aaaa";
        p.pinned_sha256 = std::string(64u, '1');
        p.pinned_crc32 = 0x12345678u;
        p.pos_offset = 0u;
        p.captured_token_origin = 0u;
        p.allow_sparse_swa_compaction = true;

        const auto k1 = MongrelKvGpuCacheKey::from_verified(p, 8192u, 0xABCDu, 1u);
        const auto k1_same = MongrelKvGpuCacheKey::from_verified(p, 8192u, 0xABCDu, 1u);
        CHECK(k1 == k1_same, "identical GPU cache keys must match");

        MongrelKvVerifiedPage p_other_tenant = p;
        p_other_tenant.isolation_salt = "mongrelkv:bbbb";
        CHECK(!(k1 == MongrelKvGpuCacheKey::from_verified(p_other_tenant, 8192u, 0xABCDu, 1u)),
              "GPU cache key must isolate tenants via isolation_salt");
        CHECK(!(k1 == MongrelKvGpuCacheKey::from_verified(p, 8192u, 0xABCDu, 2u)),
              "GPU cache key must invalidate on cache_generation bump");
        CHECK(!(k1 == MongrelKvGpuCacheKey::from_verified(p, 16384u, 0xABCDu, 1u)),
              "GPU cache key must separate context lengths");
        CHECK(!(k1 == MongrelKvGpuCacheKey::from_verified(p, 8192u, 0xBEEFu, 1u)),
              "GPU cache key must separate model geometries");
    }
}
