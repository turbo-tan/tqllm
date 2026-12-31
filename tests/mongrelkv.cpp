// Comprehensive host-only MongrelKV conformance, security, RoPE rebasing, hydration,
// speculative-decoding rollback protection, and HTTP serving API validation tests for tqLLM.
// Consumes canonical <mongrelkv.h> via tqllm's src/core/mongrelkv.{hpp,cpp} (zero duplicated codec).

#include "mongrelkv.hpp"
#include "mongrelkv_fast.hpp"
#include "kv_store.hpp"
#include "conversation_state.hpp"
#include "spec_runner.hpp"
#include "fitq_json.hpp"
#include "nemotron_h_arch.hpp"
#include "decode_rules.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#endif
#include "tools/serve/session.hpp"
#include "tools/serve/api_adapters.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace tqllm;

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);          \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

std::string read_text(const fs::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::vector<uint8_t> read_bytes(const fs::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::vector<float> read_f32_le(const fs::path & p) {
    const auto bytes = read_bytes(p);
    std::vector<float> out(bytes.size() / 4u);
    if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * 4u);
    return out;
}

std::string f32_le_sha256(const std::vector<float> & vals) {
    return mongrelkv_sha256_hex(reinterpret_cast<const uint8_t *>(vals.data()), vals.size() * sizeof(float));
}

std::string base64_encode(const std::vector<uint8_t> & in) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2u) / 3u) * 4u);
    for (size_t i = 0; i < in.size(); i += 3) {
        const uint32_t b0 = in[i];
        const uint32_t b1 = (i + 1 < in.size()) ? in[i + 1] : 0u;
        const uint32_t b2 = (i + 2 < in.size()) ? in[i + 2] : 0u;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTab[(v >> 18) & 0x3Fu]);
        out.push_back(kTab[(v >> 12) & 0x3Fu]);
        out.push_back(i + 1 < in.size() ? kTab[(v >> 6) & 0x3Fu] : '=');
        out.push_back(i + 2 < in.size() ? kTab[v & 0x3Fu] : '=');
    }
    return out;
}

fs::path find_conformance_dir() {
    if (const char * env = std::getenv("MONGRELKV_CONFORMANCE_DIR"); env && *env) {
        std::error_code ec;
        const fs::path p = fs::canonical(env, ec);
        if (!ec && fs::exists(p / "vectors.json")) return p;
    }
#ifdef TQLLM_MONGRELKV_CONFORMANCE_DIR
    {
        std::error_code ec;
        const fs::path p = fs::canonical(TQLLM_MONGRELKV_CONFORMANCE_DIR, ec);
        if (!ec && fs::exists(p / "vectors.json")) return p;
    }
#endif
    // Resolve relative to this source file without hardcoding host paths.
    fs::path here = fs::path(__FILE__).parent_path().parent_path();
    for (const fs::path & cand : {
             here / "third_party" / "mongrelkv" / "conformance",
             here.parent_path() / "mongrelkv" / "conformance",
         }) {
        std::error_code ec;
        if (fs::exists(cand / "vectors.json", ec)) return fs::canonical(cand, ec);
    }
    return fs::path();
}

fs::path make_temp_dir(const char * tag) {
    fs::path dir = fs::temp_directory_path() /
                   (std::string("tqllm_mk_") + tag + "_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    return dir;
}

struct TempDirGuard {
    fs::path dir;
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

// Minimal host FakeMemory for KvPool/KvStore speculative rollback testing.
struct HostKvMemory final : KvMemory {
    std::map<void *, size_t> dev, host;
    ~HostKvMemory() override {
        for (auto & [p, _] : dev) std::free(p);
        for (auto & [p, _] : host) std::free(p);
    }
    void * device_alloc(size_t n) override {
        void * p = std::calloc(1, n);
        if (p) dev[p] = n;
        return p;
    }
    void device_free(void * p) override {
        dev.erase(p);
        std::free(p);
    }
    void * host_alloc(size_t n) override {
        void * p = std::calloc(1, n);
        if (p) host[p] = n;
        return p;
    }
    void host_free(void * p) override {
        host.erase(p);
        std::free(p);
    }
    void copy(void * dst, const void * src, size_t n) override { std::memcpy(dst, src, n); }
};

// ---- Test 1: All 11 positive fixtures (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) ----
void test_positive_conformance(const fs::path & cdir, const Json & vectors) {
    const auto * pos = vectors.get("positive");
    CHECK(pos && pos->kind == Json::Array && pos->arr.size() >= 11u, "expected >= 11 positive vectors");
    if (!pos) return;

    MongrelKvConfig cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs.push_back(cdir.string());

    for (const auto & v : pos->arr) {
        const std::string id = v.get("id")->str;
        const std::string fmt = v.get("format")->str;
        const std::string rel = v.get("path")->str;
        const uint32_t exp_crc = static_cast<uint32_t>(v.get("crc32")->num);
        const std::string exp_sha = v.get("sha256")->str;

        MongrelKvLoadRequest req;
        req.page_path = rel;
        req.tenant_id = "conformance";
        req.expected_crc32 = exp_crc;
        req.expected_sha256 = exp_sha;

        MongrelKvVerifiedPage verified;
        const auto err = load_and_verify_mongrel_kv(cfg, req, verified);
        CHECK(err.ok(), "positive %s load failed: %s", id.c_str(), err.message.c_str());
        if (!err.ok()) continue;

        CHECK(verified.pinned_crc32 == exp_crc, "positive %s crc32 mismatch", id.c_str());
        CHECK(verified.pinned_sha256 == exp_sha, "positive %s sha256 mismatch", id.c_str());
        CHECK(verified.verify_pinned_integrity().ok(), "positive %s TOCTOU check failed", id.c_str());

        if (fmt == "MKKV") {
            const auto * lids = v.get("layer_ids");
            const uint32_t n_kv = static_cast<uint32_t>(v.get("n_kv_heads")->num);
            MkkvTargetContract target;
            target.context_length = 128;
            target.is_recurrent_model = false;
            // Include all wire layers as global + synthetic SWA layers 0, 1 to test empty-SWA compaction!
            for (const auto & lid_j : lids->arr) {
                MkkvTargetLayerContract lc;
                lc.layer_id = static_cast<uint16_t>(lid_j.num);
                lc.is_global = (lc.layer_id == 5 || lc.layer_id == 11 || lc.layer_id == 17 ||
                                lc.layer_id == 23 || lc.layer_id == 29 || lc.layer_id == 35 || lc.layer_id == 41);
                lc.has_kv = true;
                lc.n_kv_heads = n_kv;
                lc.head_dim = lc.is_global ? 512u : 256u;
                lc.rope_style = lc.is_global ? MongrelKvRopeStyle::Gemma4Proportional : MongrelKvRopeStyle::NeoX;
                lc.rope_dim = lc.is_global ? 128u : 256u;
                lc.rope_base = lc.is_global ? 1000000.0 : 10000.0;
                target.layers.push_back(lc);
            }
            // Add an unpopulated SWA layer only when page is strictly global-only (fa_5_11_17_23)
            if (v.get("scope")->str == "fa_5_11_17_23") {
                MkkvTargetLayerContract swa;
                swa.layer_id = 0;
                swa.is_global = false;
                swa.has_kv = true;
                swa.n_kv_heads = n_kv;
                swa.head_dim = 256;
                swa.rope_style = MongrelKvRopeStyle::NeoX;
                swa.rope_dim = 256;
                swa.rope_base = 10000.0;
                target.layers.push_back(swa);
            }
            MkkvHydrationPlan plan;
            const auto perr = plan_mkkv_hydration(verified, target, plan);
            CHECK(perr.ok(), "MKKV plan %s failed: %s", id.c_str(), perr.message.c_str());
            if (perr.ok()) {
                std::vector<float> flat;
                for (const auto & sl : plan.layers) {
                    flat.insert(flat.end(), sl.k_f32.begin(), sl.k_f32.end());
                    flat.insert(flat.end(), sl.v_f32.begin(), sl.v_f32.end());
                }
                const std::string got_sha = f32_le_sha256(flat);
                CHECK(got_sha == v.get("dequant_f32_le_sha256")->str,
                      "MKKV %s dequant SHA-256 mismatch: got %s want %s",
                      id.c_str(), got_sha.c_str(), v.get("dequant_f32_le_sha256")->str.c_str());
                if (v.get("scope")->str == "fa_5_11_17_23") {
                    CHECK(plan.sparse_global_only && plan.swa_skip_lo == 0 && plan.swa_skip_hi == plan.n_tokens,
                          "MKKV %s expected sparse empty-SWA compaction", id.c_str());
                }
            }
        } else if (fmt == "MHSP") {
            MhspTargetContract target;
            target.supports_mhsp = true;
            target.context_length = 128;
            target.vocab_size = 100000;
            target.n_layers = static_cast<uint32_t>(v.get("n_layers")->num);
            target.n_gdn = static_cast<uint32_t>(v.get("n_gdn")->num);
            target.n_qsa = static_cast<uint32_t>(v.get("n_qsa")->num);
            MhspHydrationPlan plan;
            const auto perr = plan_mhsp_hydration(verified, target, plan);
            CHECK(perr.ok(), "MHSP plan %s failed: %s", id.c_str(), perr.message.c_str());
            if (perr.ok()) {
                std::vector<float> kv_flat, st_flat;
                for (const auto & l : plan.layers) {
                    if (l.has_gdn) st_flat.insert(st_flat.end(), l.gdn_state.begin(), l.gdn_state.end());
                    if (l.has_kv) {
                        kv_flat.insert(kv_flat.end(), l.k_f32.begin(), l.k_f32.end());
                        kv_flat.insert(kv_flat.end(), l.v_f32.begin(), l.v_f32.end());
                    }
                }
                CHECK(f32_le_sha256(kv_flat) == v.get("decoded_kv_f32_le_sha256")->str,
                      "MHSP %s decoded KV SHA-256 mismatch", id.c_str());
                CHECK(f32_le_sha256(st_flat) == v.get("decoded_state_f32_le_sha256")->str,
                      "MHSP %s decoded GDN state SHA-256 mismatch", id.c_str());
                CHECK(f32_le_sha256(plan.ple_conv) == v.get("ple_conv_f32_le_sha256")->str,
                      "MHSP %s PLE conv SHA-256 mismatch", id.c_str());
            }
            // Fail closed on unsupported architecture!
            MhspTargetContract unsup = target;
            unsup.supports_mhsp = false;
            MhspHydrationPlan dummy;
            const auto uerr = plan_mhsp_hydration(verified, unsup, dummy);
            CHECK(uerr.kind == MongrelKvErrorKind::UnsupportedArchitecture,
                  "MHSP %s must fail closed UnsupportedArchitecture on non-Qwen4", id.c_str());
        } else if (fmt == "CHSP") {
            ChspTargetContract target;
            target.supports_chsp = true;
            target.context_length = 128;
            target.n_mamba = static_cast<uint32_t>(v.get("n_mamba")->num);
            target.n_attn = static_cast<uint32_t>(v.get("n_attn")->num);
            target.rope_dim = 0;  // pure NoPE
            ChspHydrationPlan plan;
            const auto perr = plan_chsp_hydration(verified, target, plan);
            CHECK(perr.ok(), "CHSP plan %s failed: %s", id.c_str(), perr.message.c_str());
            if (perr.ok()) {
                std::vector<float> kv_flat, ssm_flat;
                for (const auto & m : plan.mamba_layers) {
                    ssm_flat.insert(ssm_flat.end(), m.ssm_state.begin(), m.ssm_state.end());
                }
                for (const auto & a : plan.attn_layers) {
                    kv_flat.insert(kv_flat.end(), a.k_f32.begin(), a.k_f32.end());
                    kv_flat.insert(kv_flat.end(), a.v_f32.begin(), a.v_f32.end());
                }
                CHECK(f32_le_sha256(kv_flat) == v.get("decoded_kv_f32_le_sha256")->str,
                      "CHSP %s KV SHA-256 mismatch", id.c_str());
                CHECK(f32_le_sha256(ssm_flat) == v.get("decoded_ssm_f32_le_sha256")->str,
                      "CHSP %s SSM SHA-256 mismatch", id.c_str());
                CHECK(f32_le_sha256(plan.last_hidden) == v.get("last_hidden_f32_le_sha256")->str,
                      "CHSP %s last_hidden SHA-256 mismatch", id.c_str());
            }
            // Fail closed on unsupported architecture!
            ChspTargetContract unsup = target;
            unsup.supports_chsp = false;
            ChspHydrationPlan dummy;
            const auto uerr = plan_chsp_hydration(verified, unsup, dummy);
            CHECK(uerr.kind == MongrelKvErrorKind::UnsupportedArchitecture,
                  "CHSP %s must fail closed UnsupportedArchitecture on non-Nemotron-H", id.c_str());
        }
    }

    // MKKV v2 export + re-decode roundtrip.
    std::vector<MkkvExportLayer> ex_layers;
    const uint16_t bolt_layers[4] = {5, 11, 17, 23};
    for (int i = 0; i < 4; ++i) {
        MkkvExportLayer el;
        el.layer_id = bolt_layers[i];
        el.is_global = true;
        el.head_dim = 512;
        el.quant = (el.layer_id == 23) ? MongrelKvQuant::Int8Group32 : MongrelKvQuant::Int4Group32;
        el.k_f32.resize(2u * 2u * 512u, 0.25f * static_cast<float>(i + 1));
        el.v_f32.resize(2u * 2u * 512u, -0.5f * static_cast<float>(i + 1));
        ex_layers.push_back(std::move(el));
    }
    std::vector<uint8_t> encoded;
    const auto enc_err = encode_mkkv_page(4, /*version2_mixed=*/true, MongrelKvQuant::Int4Group32, 2, 2, ex_layers, true, encoded);
    CHECK(enc_err.ok() && !encoded.empty(), "MKKV v2 export failed: %s", enc_err.message.c_str());
}

// ---- Test 2: All 33 adversarial negative binary fixtures MUST fail closed ----
void test_negative_conformance(const fs::path & cdir, const Json & vectors) {
    const auto * negs = vectors.get("negative");
    CHECK(negs && negs->kind == Json::Array && negs->arr.size() >= 33u, "expected >= 33 negative vectors");
    if (!negs) return;

    MongrelKvConfig cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs.push_back(cdir.string());

    for (const auto & v : negs->arr) {
        const std::string id = v.get("id")->str;
        MongrelKvLoadRequest req;
        req.page_path = v.get("path")->str;
        req.tenant_id = "neg";
        MongrelKvVerifiedPage out;
        const auto err = load_and_verify_mongrel_kv(cfg, req, out);
        CHECK(!err.ok(), "negative fixture %s unexpectedly succeeded", id.c_str());
    }
}

// ---- Test 3: All 3 FP64 RoPE vectors + fail-closed guards ----
void test_rope_conformance(const fs::path & cdir, const Json & vectors) {
    const auto * ropes = vectors.get("rope");
    CHECK(ropes && ropes->kind == Json::Array && ropes->arr.size() == 3u, "expected 3 RoPE vectors");
    if (!ropes) return;

    for (const auto & v : ropes->arr) {
        const std::string id = v.get("id")->str;
        const std::string style_s = v.get("style")->str;
        MongrelKvRopeStyle style = MongrelKvRopeStyle::None;
        if (style_s == "gemma4_proportional") style = MongrelKvRopeStyle::Gemma4Proportional;
        else if (style_s == "neox") style = MongrelKvRopeStyle::NeoX;
        else if (style_s == "norm") style = MongrelKvRopeStyle::Norm;

        auto keys = read_f32_le(cdir / v.get("input_f32_path")->str);
        const auto expected = read_f32_le(cdir / v.get("expected_f32_path")->str);
        const auto err = mongrelkv_rebase_rope_keys_f32(
            keys,
            static_cast<size_t>(v.get("n_vectors")->num),
            static_cast<int64_t>(v.get("delta_pos")->num),
            style,
            static_cast<size_t>(v.get("head_dim")->num),
            static_cast<size_t>(v.get("rope_dim")->num),
            v.get("rope_base")->num,
            v.get("freq_scale")->num,
            /*has_k_norm_after_rope=*/false,
            /*ext_factor=*/0.0,
            {});
        CHECK(err.ok(), "RoPE vector %s failed: %s", id.c_str(), err.message.c_str());
        double max_abs = 0.0;
        for (size_t i = 0; i < keys.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(keys[i]) - static_cast<double>(expected[i])));
        }
        CHECK(max_abs <= v.get("max_abs_tol")->num, "RoPE %s max_abs=%g exceeds tol", id.c_str(), max_abs);
    }

    // Fail-closed guards: post-RoPE K-norm and YaRN ext_factor != 0 with non-zero delta_pos.
    std::vector<float> dummy(64, 1.0f);
    CHECK(!mongrelkv_rebase_rope_keys_f32(dummy, 1, 16, MongrelKvRopeStyle::NeoX, 64, 32, 10000.0, 1.0, true, 0.0, {}).ok(),
          "post-RoPE K-norm with delta_pos != 0 must fail closed");
    CHECK(!mongrelkv_rebase_rope_keys_f32(dummy, 1, 16, MongrelKvRopeStyle::NeoX, 64, 32, 10000.0, 1.0, false, 0.5, {}).ok(),
          "YaRN ext_factor != 0 with delta_pos != 0 must fail closed");
}

// ---- Test 4: Security bundle, HMAC, golden cache salt, negative_security (8 cases), POSIX confinement ----
void test_security_and_confinement(const fs::path & cdir, const Json & vectors) {
    const auto * sec = vectors.get("security");
    const auto * bundle = sec->get("bound_bundle");
    const auto * salt_v = sec->get("cache_salt_golden");

    // 4a. Golden binary cache-salt transcript parity.
    std::vector<std::string> shas;
    for (const auto & s : salt_v->get("page_sha256s")->arr) shas.push_back(s.str);
    std::string computed_salt;
    CHECK(mongrelkv_derive_cache_salt(
              salt_v->get("tenant_id")->str,
              static_cast<uint32_t>(salt_v->get("pos_offset")->num),
              salt_v->get("system_prompt_sha256")->str,
              salt_v->get("base_fingerprint")->str,
              shas,
              computed_salt)
              .ok(),
          "golden cache salt derivation failed");
    CHECK(computed_salt == salt_v->get("expected_salt")->str,
          "golden cache salt mismatch: got %s want %s",
          computed_salt.c_str(), salt_v->get("expected_salt")->str.c_str());

    // 4b. Standard cache_salt spoofing escape.
    CHECK(mongrelkv_escape_standard_cache_salt("mongrelkv:deadbeef") == "standard:mongrelkv:deadbeef",
          "spoofed mongrelkv: salt must escape to standard:mongrelkv:");
    CHECK(mongrelkv_escape_standard_cache_salt("tenant-normal") == "tenant-normal",
          "normal cache_salt should remain unchanged");

    // 4c. Complete bound bundle verification (.mkkv + .manifest.json + .raw + mindfall_base_fingerprint.json + HMAC).
    MongrelKvConfig cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs.push_back(cdir.string());
    const std::string hmac_key = bundle->get("hmac_key_utf8")->str;
    cfg.hmac_key.assign(hmac_key.begin(), hmac_key.end());
    CHECK(cfg.load_base_fingerprint_file((cdir / bundle->get("base_fingerprint_path")->str).string()).ok(),
          "load mindfall_base_fingerprint.json failed");
    cfg.expected_system_prompt_sha256 = bundle->get("expected_system_prompt_sha256")->str;
    cfg.require_system_prompt_sha256 = true;
    cfg.require_manifest = true;
    cfg.require_checksum = true;

    MongrelKvLoadRequest req;
    req.page_path = bundle->get("page_path")->str;
    req.manifest_path = bundle->get("manifest_path")->str;
    req.raw_path = bundle->get("raw_path")->str;
    req.tenant_id = "tenant-alpha";
    req.expected_crc32 = static_cast<uint32_t>(bundle->get("expected_crc32")->num);
    req.expected_sha256 = bundle->get("expected_page_sha256")->str;
    req.request_system_prompt_sha256 = bundle->get("expected_system_prompt_sha256")->str;
    req.request_base_fingerprint = bundle->get("expected_vo_basis_sha256")->str;

    MongrelKvVerifiedPage verified;
    const auto berr = load_and_verify_mongrel_kv(cfg, req, verified);
    CHECK(berr.ok(), "bound bundle must verify: %s", berr.message.c_str());

    // Worker TOCTOU tamper detection!
    MongrelKvVerifiedPage tampered = verified;
    tampered.page_bytes[tampered.page_bytes.size() - 1] ^= 0x01u;
    CHECK(!tampered.verify_pinned_integrity().ok(), "tampered page must fail TOCTOU re-verify");

    // 4d. All 8 negative_security vectors MUST fail closed.
    const auto * neg_sec = vectors.get("negative_security");
    CHECK(neg_sec && neg_sec->kind == Json::Array && neg_sec->arr.size() >= 8u, "expected >= 8 negative_security");
    if (neg_sec) {
        // Corrupt CRC32
        {
            MongrelKvConfig c;
            c.allowed_page_dirs.push_back(cdir.string());
            MongrelKvLoadRequest r;
            r.page_path = neg_sec->arr[0].get("page_path")->str;
            r.expected_crc32 = static_cast<uint32_t>(neg_sec->arr[0].get("expected_crc32")->num);
            MongrelKvVerifiedPage o;
            CHECK(!load_and_verify_mongrel_kv(c, r, o).ok(), "corrupt CRC32 must fail");
        }
        // Wrong HMAC key
        {
            MongrelKvConfig wrong_hmac = cfg;
            wrong_hmac.hmac_key = {'w', 'r', 'o', 'n', 'g'};
            MongrelKvVerifiedPage o;
            CHECK(!load_and_verify_mongrel_kv(wrong_hmac, req, o).ok(), "wrong HMAC key must fail");
        }
        // System prompt mismatch
        {
            MongrelKvLoadRequest r = req;
            r.request_system_prompt_sha256 = neg_sec->arr[2].get("wrong_system_prompt_sha256")->str;
            MongrelKvVerifiedPage o;
            CHECK(!load_and_verify_mongrel_kv(cfg, r, o).ok(), "system_prompt_sha256 mismatch must fail");
        }
        // Base fingerprint mismatch
        {
            MongrelKvLoadRequest r = req;
            r.request_base_fingerprint = neg_sec->arr[3].get("wrong_vo_basis_sha256")->str;
            MongrelKvVerifiedPage o;
            CHECK(!load_and_verify_mongrel_kv(cfg, r, o).ok(), "vo_basis_sha256 mismatch must fail");
        }
        // Manifest-less provenance bypass (attacker echoes expected digests)
        {
            TempDirGuard tg{make_temp_dir("manifestless")};
            fs::copy_file(cdir / bundle->get("page_path")->str, tg.dir / "bare.mkkv");
            MongrelKvConfig bc;
            bc.allowed_page_dirs.push_back(tg.dir.string());
            bc.expected_system_prompt_sha256 = bundle->get("expected_system_prompt_sha256")->str;
            bc.require_system_prompt_sha256 = true;
            bc.expected_vo_basis_sha256 = bundle->get("expected_vo_basis_sha256")->str;
            bc.require_base_fingerprint = true;
            MongrelKvLoadRequest r;
            r.page_path = "bare.mkkv";
            r.request_system_prompt_sha256 = bc.expected_system_prompt_sha256;
            r.request_base_fingerprint = bc.expected_vo_basis_sha256;
            MongrelKvVerifiedPage o;
            CHECK(!load_and_verify_mongrel_kv(bc, r, o).ok(), "manifest-less bypass must fail closed");
        }
        // Unbound HMAC manifest, unknown field manifest, duplicate key manifest
        for (size_t idx = 5; idx < neg_sec->arr.size(); ++idx) {
            const auto & c = neg_sec->arr[idx];
            const std::string cid = c.get("id")->str;
            MongrelKvConfig uc;
            uc.allowed_page_dirs.push_back(cdir.string());
            const std::string k = c.get("hmac_key_utf8")->str;
            uc.hmac_key.assign(k.begin(), k.end());
            MongrelKvLoadRequest r;
            r.page_path = c.get("page_path") ? c.get("page_path")->str : bundle->get("page_path")->str;
            r.manifest_path = c.get("manifest_path")->str;
            r.raw_path = c.get("raw_path") ? c.get("raw_path")->str : bundle->get("raw_path")->str;
            MongrelKvVerifiedPage o;
            CHECK(!load_and_verify_mongrel_kv(uc, r, o).ok(),
                  "negative_security %s must fail closed", cid.c_str());
        }
    }

    // 4e. Real POSIX filesystem confinement: traversal, outside dir, leaf symlink, dir symlink,
    //     sidecar symlink, and real mkfifo FIFO (non-blocking rejection!).
    {
        TempDirGuard tg{make_temp_dir("posix")};
        const fs::path allowed = tg.dir / "allowed";
        const fs::path outside = tg.dir / "outside";
        fs::create_directories(allowed / "sub");
        fs::create_directories(outside);
        const fs::path valid_src = cdir / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
        fs::copy_file(valid_src, allowed / "ok.mkkv");
        fs::copy_file(valid_src, outside / "secret.mkkv");

        MongrelKvConfig pc;
        pc.allowed_page_dirs.push_back(allowed.string());
        MongrelKvVerifiedPage out;

        // Disabled config fails closed.
        {
            MongrelKvLoadRequest r;
            r.page_path = "ok.mkkv";
            CHECK(load_and_verify_mongrel_kv(MongrelKvConfig::disabled(), r, out).kind == MongrelKvErrorKind::Disabled,
                  "disabled config must fail closed");
        }
        // Traversal ".." rejected.
        {
            MongrelKvLoadRequest r;
            r.page_path = "../outside/secret.mkkv";
            CHECK(!load_and_verify_mongrel_kv(pc, r, out).ok(), "'..' traversal must fail closed");
        }
        // Outside absolute path rejected.
        {
            MongrelKvLoadRequest r;
            r.page_path = (outside / "secret.mkkv").string();
            CHECK(!load_and_verify_mongrel_kv(pc, r, out).ok(), "outside path must fail closed");
        }
#if !defined(_WIN32)
        // Leaf symlink rejected.
        fs::create_symlink(outside / "secret.mkkv", allowed / "leaf_link.mkkv");
        {
            MongrelKvLoadRequest r;
            r.page_path = "leaf_link.mkkv";
            CHECK(!load_and_verify_mongrel_kv(pc, r, out).ok(), "leaf symlink must fail closed");
        }
        // Directory symlink rejected.
        fs::create_symlink(outside, allowed / "dir_link");
        {
            MongrelKvLoadRequest r;
            r.page_path = "dir_link/secret.mkkv";
            CHECK(!load_and_verify_mongrel_kv(pc, r, out).ok(), "directory symlink must fail closed");
        }
        // Planted symlink sidecar beside valid page MUST fail closed!
        fs::copy_file(valid_src, allowed / "with_bad_sidecar.mkkv");
        fs::create_symlink(cdir / bundle->get("manifest_path")->str, allowed / "with_bad_sidecar.manifest.json");
        {
            MongrelKvLoadRequest r;
            r.page_path = "with_bad_sidecar.mkkv";
            CHECK(!load_and_verify_mongrel_kv(pc, r, out).ok(), "planted symlink sidecar must fail closed");
        }
        // Real POSIX FIFO (mkfifo) MUST fail closed immediately without blocking!
        const fs::path fifo_path = allowed / "evil.mkkv";
        CHECK(::mkfifo(fifo_path.c_str(), 0600) == 0, "mkfifo failed");
        {
            MongrelKvLoadRequest r;
            r.page_path = "evil.mkkv";
            CHECK(!load_and_verify_mongrel_kv(pc, r, out).ok(), "POSIX FIFO must fail closed non-blocking");
        }
#endif
    }
}

// ---- Test 5: Speculative decoding rollback protection (KvStore + SpecRunner + MongrelKvSpecGuard) ----
void test_speculative_rollback_preserves_injected_kv_pages(const fs::path & cdir) {
    // Hydrate a real MKKV v2 page into a paged KvStore, arm protected_prefix + MongrelKvSpecGuard,
    // and execute 120 randomized chain & tree speculative verify/reject/rollback cycles.
    // Assert injected KV prefix pages [0, injected_end) remain bit-for-bit identical and never evicted!
    MongrelKvConfig cfg;
    cfg.allowed_page_dirs.push_back(cdir.string());
    MongrelKvLoadRequest req;
    req.page_path = "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
    req.pos_offset = 4;  // warmed 4-token prefix + 4 injected tokens => injected_end = 8
    MongrelKvVerifiedPage verified;
    CHECK(load_and_verify_mongrel_kv(cfg, req, verified).ok(), "spec test MKKV load failed");

    MkkvTargetContract contract;
    contract.context_length = 64;
    const uint16_t glayers[4] = {5, 11, 17, 23};
    for (uint16_t lid : glayers) {
        MkkvTargetLayerContract lc;
        lc.layer_id = lid;
        lc.is_global = true;
        lc.has_kv = true;
        lc.n_kv_heads = 2;
        lc.head_dim = 512;
        lc.rope_style = MongrelKvRopeStyle::Gemma4Proportional;
        lc.rope_dim = 128;
        lc.rope_base = 1000000.0;
        contract.layers.push_back(lc);
    }
    MkkvHydrationPlan plan;
    CHECK(plan_mkkv_hydration(verified, contract, plan).ok(), "spec test MKKV plan failed");
    CHECK(plan.new_position == 8u, "expected new_position=8");

    // Create a paged KvPool with page=4 positions (so injected [0, 8) spans logical pages 0 & 1!).
    const size_t row_bytes = 2u * 512u * sizeof(uint16_t);
    HostKvMemory mem;
    KvGeometry geom;
    geom.layers = 4;
    geom.key_row = row_bytes;
    geom.value_row = row_bytes;
    geom.page = 4;
    KvPool pool(mem, geom, /*device_pages=*/16, /*host_pages=*/8);
    auto store = kv_store_policy("tiered")->make(pool, /*context=*/64);
    CHECK(store->reserve(plan.new_position), "reserve injected pages failed");

    // Write injected BF16 K/V rows into [pos_offset, new_position) = [4, 8).
    for (int l = 0; l < 4; ++l) {
        const auto & sl = plan.layers[size_t(l)];
        for (uint32_t t = 0; t < plan.n_tokens; ++t) {
            void * kdst = store->row(l, true, static_cast<int64_t>(plan.pos_offset + t));
            void * vdst = store->row(l, false, static_cast<int64_t>(plan.pos_offset + t));
            CHECK(kdst && vdst, "injected KV row pointer null");
            std::memcpy(kdst, sl.k_bf16.data() + size_t(t) * 2u * 512u, row_bytes);
            std::memcpy(vdst, sl.v_bf16.data() + size_t(t) * 2u * 512u, row_bytes);
        }
    }

    auto snapshot_injected_kv = [&]() -> std::vector<uint8_t> {
        std::vector<uint8_t> buf;
        buf.reserve(4u * 2u * plan.n_tokens * row_bytes);
        for (int l = 0; l < 4; ++l) {
            for (uint32_t t = 0; t < plan.n_tokens; ++t) {
                const auto * kp = static_cast<const uint8_t *>(store->row(l, true, static_cast<int64_t>(plan.pos_offset + t)));
                const auto * vp = static_cast<const uint8_t *>(store->row(l, false, static_cast<int64_t>(plan.pos_offset + t)));
                buf.insert(buf.end(), kp, kp + row_bytes);
                buf.insert(buf.end(), vp, vp + row_bytes);
            }
        }
        return buf;
    };

    const auto before_bytes = snapshot_injected_kv();
    const std::string before_sha = mongrelkv_sha256_hex(before_bytes.data(), before_bytes.size());

    // Pin injected KV pages on device and arm MongrelKvSpecGuard!
    store->pin(static_cast<int64_t>(plan.new_position));
    MongrelKvSpecGuard guard(plan.new_position, before_sha);

    // 5a. Offload of pinned injected pages MUST be refused.
    CHECK(!store->offload(0), "offload of pinned page 0 must fail");
    CHECK(!store->offload(1), "offload of pinned page 1 must fail");

    // 5b. Attempting to verify inside injected prefix MUST be rejected by guard.
    CHECK(!guard.can_verify_at(0), "verify at pos 0 must be rejected");
    CHECK(!guard.can_verify_at(7), "verify at pos 7 must be rejected");
    CHECK(guard.can_verify_at(8), "verify at pos 8 must be allowed");

    // 5c. Run SpecRunner across chain and tree speculative decode steps with forced rejections & rollbacks!
    struct SpecTestRule : spec::SpecRule {};
    std::mt19937_64 rng(42);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<uint32_t> out{101u};
        uint32_t pending = 101u;
        uint32_t pos = plan.new_position;  // starts right at injected boundary = 8
        spec::SpecCounters counters;
        spec::SpecRunner<SpecTestRule> runner;

        struct Ops {
            KvStore & store;
            MongrelKvSpecGuard & guard;
            std::mt19937_64 & rng;
            bool tree;
            bool ends(uint32_t t) const { return t == 0; }
            void begin() {}
            int depth() const { return 5; }
            bool draft(int budget, spec::SpecBlock<> & b) {
                if (tree) b.parent.assign(1, -1);
                for (int i = 0; i < budget; ++i) {
                    b.tok.push_back(1u + static_cast<uint32_t>(rng() % 30u));
                    if (tree) b.parent.push_back(i == 0 ? 0 : static_cast<int>(rng() % static_cast<uint64_t>(i + 1)));
                }
                return b.drafts() > 0;
            }
            uint32_t plain(uint32_t) { return 1u + static_cast<uint32_t>(rng() % 30u); }
            void verify(spec::SpecBlock<> & b) {
                // Simulate speculative write of all draft rows into KvStore past injected boundary!
                const int64_t end_pos = std::max<int64_t>(store.reserved(), static_cast<int64_t>(guard.injected_prefix_end()) + b.rows());
                CHECK(store.reserve(end_pos), "spec verify reserve failed");
                for (int r = 0; r < b.rows(); ++r) {
                    const int64_t write_pos = static_cast<int64_t>(guard.injected_prefix_end()) + r;
                    for (int l = 0; l < 4; ++l) {
                        std::memset(store.row(l, true, write_pos), 0xAB, 2u * 512u * 2u);
                        std::memset(store.row(l, false, write_pos), 0xCD, 2u * 512u * 2u);
                    }
                }
            }
            uint32_t target(const spec::SpecBlock<> &, int, int) {
                // Force high rejection rate so rollbacks happen constantly!
                return 1u + static_cast<uint32_t>(rng() % 30u);
            }
            void commit(const spec::SpecBlock<> &, const spec::SpecWalk<> & w) {
                // Roll back rejected speculative pages strictly to or past the injected prefix boundary.
                const int64_t floor_pos = static_cast<int64_t>(guard.injected_prefix_end());
                const int64_t keep_pos = std::max(floor_pos, floor_pos + w.rows() - 2);
                store.truncate(keep_pos);
            }
            void emitted(const uint32_t *, size_t) {}
        };

        for (int step = 0; step < 6; ++step) {
            CHECK(guard.can_verify_at(pos), "spec step pos fell below injected boundary");
            if (!runner.advance({out, pending, pos, 24u, 64u}, counters, Ops{*store, guard, rng, (trial % 2) == 1})) {
                break;
            }
            const auto after_step = snapshot_injected_kv();
            CHECK(guard.verify_prefix_bytes(after_step.data(), after_step.size()),
                  "speculative rollback corrupted injected KV prefix on trial %d step %d", trial, step);
        }
        // Reset draft pages back to injected prefix floor (must keep [0, 8) intact!).
        store->truncate(static_cast<int64_t>(plan.new_position));
        const auto after_trial = snapshot_injected_kv();
        CHECK(after_trial == before_bytes, "injected KV pages mutated after trial %d", trial);
    }

    // Release at request end.
    store->pin(0);
    store->truncate(0);
    CHECK(store->pages() == 0, "expected full release after unpinning");
}

// ---- Test 6: HTTP serving API validation, adapters, cache_salt escaping & ConversationStateStore isolation ----
void test_serving_api_and_cache_isolation(const fs::path & cdir, const Json & vectors) {
    const auto * bundle = vectors.get("security")->get("bound_bundle");
    const fs::path valid_page = cdir / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
    const auto valid_bytes = read_bytes(valid_page);
    const std::string valid_b64 = base64_encode(valid_bytes);

    // Save/restore global ServeOptions cleanly.
    const auto saved_opts = tqserve::serve_options();
    struct OptsRestore {
        tqserve::ServeOptions orig;
        ~OptsRestore() { tqserve::serve_options() = orig; }
    } restore{saved_opts};

    // 6a. Disabled by default: zero behavior change on standard requests (including empty/non-text
    //     cache_salt); explicit MongrelKV request fails closed (HTTP 400 -> req.ok == false).
    tqserve::serve_options().mongrel_kv = MongrelKvConfig::disabled();
    {
        for (const char * body : {
                 R"({"model":"m","messages":[{"role":"user","content":"hi"}],"cache_salt":"mongrelkv:forged"})",
                 R"({"model":"m","messages":[{"role":"user","content":"hi"}],"cache_salt":""})",
                 R"({"model":"m","messages":[{"role":"user","content":"hi"}],"cache_salt":123})",
             }) {
            const auto std_req = tqserve::parse_request(body, 64, "", true);
            CHECK(std_req.ok, "disabled-mode standard request must not fail: %s", std_req.error.c_str());
            CHECK(!std_req.mongrel_kv.has_value(), "standard request must not attach mongrel_kv");
            CHECK(std_req.cache_salt.empty(), "disabled-mode must leave cache_salt untouched");
        }

        const auto dis_req = tqserve::parse_request(
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":")") +
                "positive/mkkv_v2_mixed_l23q8_restq4.mkkv\"}}",
            64, "", true);
        CHECK(!dis_req.ok && dis_req.error.find("mongrel_kv_disabled") != std::string::npos,
              "disabled mongrel_kv must return HTTP 400 error, got ok=%d err=%s", int(dis_req.ok), dis_req.error.c_str());
    }

    // 6b. Enabled allowlist: spoofed standard cache_salt is escaped; valid disk page attaches mongrelkv:<sha256> salt.
    tqserve::serve_options().mongrel_kv = MongrelKvConfig::disabled();
    tqserve::serve_options().mongrel_kv.allowed_page_dirs.push_back(cdir.string());
    {
        const auto std_req = tqserve::parse_request(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}],"cache_salt":"mongrelkv:forged"})",
            64, "", true);
        CHECK(std_req.ok, "enabled-mode standard request failed: %s", std_req.error.c_str());
        CHECK(std_req.cache_salt == "standard:mongrelkv:forged",
              "spoofed cache_salt not escaped when enabled: %s", std_req.cache_salt.c_str());

        const auto ok_req = tqserve::parse_request(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":"positive/mkkv_v2_mixed_l23q8_restq4.mkkv","tenant_id":"t1"}})",
            64, "", true);
        CHECK(ok_req.ok && ok_req.mongrel_kv.has_value(), "valid disk page failed: %s", ok_req.error.c_str());
        if (ok_req.mongrel_kv) {
            CHECK(ok_req.mongrel_kv->n_tokens == 4u, "expected n_tokens=4");
            CHECK(ok_req.cache_salt.rfind("mongrelkv:", 0) == 0, "expected mongrelkv: isolated salt");
        }
    }

    // 6c. Fail-closed HTTP 400 checks: unknown field, traversal, bad magic, enable_thinking=true,
    //     multimodal image + mongrel_kv, non-text system content block, /v1/completions system-prompt bypass!
    {
        const std::vector<std::pair<std::string, bool>> bad_bodies = {
            {R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":"positive/mkkv_v2_mixed_l23q8_restq4.mkkv","extra_bogus":1}})", true},
            {R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":"../etc/passwd"}})", true},
            {R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":"negative/bad_magic.bin"}})", true},
            {R"({"model":"m","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true},"mongrel_kv":{"page_path":"positive/mkkv_v2_mixed_l23q8_restq4.mkkv"}})", true},
            {R"({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}],"mongrel_kv":{"page_path":"positive/mkkv_v2_mixed_l23q8_restq4.mkkv"}})", true},
            {R"({"model":"m","messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":"x"}}]},{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":"positive/mkkv_v2_mixed_l23q8_restq4.mkkv"}})", true},
            {R"({"model":"m","messages":[{"role":"system","content":"actual system"},{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":"positive/mkkv_v2_mixed_l23q8_restq4.mkkv","system_prompt_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}})", true},
            // /v1/completions bypass on manifest-bound system_prompt_sha256!
            {std::string(R"({"model":"m","prompt":"hi","mongrel_kv":{"page_path":")") + bundle->get("page_path")->str +
                 R"(","manifest_path":")" + bundle->get("manifest_path")->str + R"(","raw_path":")" +
                 bundle->get("raw_path")->str + R"("}})", false},
        };
        for (size_t i = 0; i < bad_bodies.size(); ++i) {
            const auto r = tqserve::parse_request(bad_bodies[i].first, 64, "", bad_bodies[i].second);
            CHECK(!r.ok, "bad HTTP request #%zu unexpectedly succeeded", i);
        }
    }

    // 6d. Inline base64: allowed when enabled, unsigned inline manifest_json without HMAC rejected,
    //     OpenAI Responses (/v1/responses) & Anthropic Messages (/v1/messages) adapters forward mongrel_kv
    //     and fail closed on thinking/reasoning!
    tqserve::serve_options().mongrel_kv.allow_inline_pages = true;
    {
        std::string aerr;
        const std::string resp_chat = tqserve::responses_to_chat(
            std::string(R"({"model":"m","input":"hi","mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})", aerr);
        CHECK(aerr.empty(), "responses_to_chat failed: %s", aerr.c_str());
        const auto r_ok = tqserve::parse_request(resp_chat, 64, "", true);
        CHECK(r_ok.ok && r_ok.mongrel_kv.has_value(), "responses inline page failed: %s", r_ok.error.c_str());

        // Responses with reasoning + mongrel_kv MUST fail closed!
        const std::string resp_think = tqserve::responses_to_chat(
            std::string(R"({"model":"m","input":"hi","reasoning":{"effort":"high"},"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})", aerr);
        CHECK(!tqserve::parse_request(resp_think, 64, "", true).ok, "responses reasoning+mongrel_kv must fail closed");

        // Anthropic Messages with thinking enabled + mongrel_kv MUST fail closed!
        const std::string anth_think = tqserve::messages_to_chat(
            std::string(R"({"model":"m","max_tokens":16,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})", aerr);
        CHECK(!tqserve::parse_request(anth_think, 64, "", true).ok, "anthropic thinking+mongrel_kv must fail closed");

        // Unsigned inline manifest_json without HMAC key MUST fail closed!
        const auto unsigned_m = tqserve::parse_request(
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_base64":")") + valid_b64 + R"(","manifest_json":"{}"}})",
            64, "", true);
        CHECK(!unsigned_m.ok, "unsigned inline manifest_json without HMAC key must fail closed");

        // chat_template_kwargs, effort, output_config, thinking+budget, and live LoRA/mode bypasses MUST fail closed!
        const std::vector<std::string> thinking_bypasses = {
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true},"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"thinking":true},"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"thinking_mode":"thinking"},"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":"high"},"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"effort":"high","mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"max_thinking_tokens":128,"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"thinking_budget_tokens":512,"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning":{"max_tokens":512},"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"output_config":{"effort":"high"},"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"lora":[{"id":0,"scale":1.0}],"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mode":"decide","mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
        };
        for (size_t i = 0; i < thinking_bypasses.size(); ++i) {
            const auto r_bad = tqserve::parse_request(thinking_bypasses[i], 64, "", true);
            CHECK(!r_bad.ok, "thinking/LoRA bypass %zu must fail closed", i);
        }

        // Anthropic Messages output_config.effort & disabled-with-budget_tokens MUST fail closed!
        {
            std::string aerr2;
            const std::string anth_oc = tqserve::messages_to_chat(
                std::string(R"({"model":"m","max_tokens":16,"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})", aerr2);
            CHECK(!tqserve::parse_request(anth_oc, 64, "", true).ok, "anthropic output_config.effort+mongrel_kv must fail closed");

            const std::string anth_dis_bud = tqserve::messages_to_chat(
                std::string(R"({"model":"m","max_tokens":16,"thinking":{"type":"disabled","budget_tokens":1024},"messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})", aerr2);
            CHECK(!tqserve::parse_request(anth_dis_bud, 64, "", true).ok, "anthropic thinking disabled+budget_tokens+mongrel_kv must fail closed");

            std::string rerr2;
            const std::string resp_null_r = tqserve::responses_to_chat(
                std::string(R"({"model":"m","input":"hi","reasoning":null,"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})", rerr2);
            CHECK(rerr2.empty() && tqserve::parse_request(resp_null_r, 64, "", true).ok,
                  "responses reasoning:null + mongrel_kv must be allowed");

            const std::string resp_en_r = tqserve::responses_to_chat(
                std::string(R"({"model":"m","input":"hi","reasoning":{"effort":"none","enabled":true},"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})", rerr2);
            CHECK(!tqserve::parse_request(resp_en_r, 64, "", true).ok,
                  "responses reasoning {effort:none,enabled:true} + mongrel_kv must fail closed");
        }

        // [P1-1] Explicit per-request base_fingerprint or system_prompt_sha256 on a manifest-less
        // page MUST fail closed (never silently ignored)!
        {
            const auto r_bfp_noman = tqserve::parse_request(
                std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_base64":")") + valid_b64 +
                R"(","base_fingerprint":"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420"}})",
                64, "", true);
            CHECK(!r_bfp_noman.ok, "explicit base_fingerprint on manifest-less page must fail closed");

            const std::string empty_sha = mongrelkv_sha256_hex(nullptr, 0);
            const auto r_sys_noman = tqserve::parse_request(
                std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_base64":")") + valid_b64 +
                R"(","system_prompt_sha256":")" + empty_sha + R"("}})",
                64, "", true);
            CHECK(!r_sys_noman.ok, "explicit system_prompt_sha256 on manifest-less page must fail closed");
        }

        // [P1-2] /v1/completions MUST unconditionally reject system_prompt_sha256-bound policy even for sha256("")!
        {
            const auto saved = tqserve::serve_options().mongrel_kv;
            auto & mk = tqserve::serve_options().mongrel_kv;
            mk.expected_system_prompt_sha256 = mongrelkv_sha256_hex(nullptr, 0);
            mk.require_system_prompt_sha256 = true;
            const auto r_comp = tqserve::parse_request(
                std::string(R"({"model":"m","prompt":"hello","mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
                64, "", /*chat_endpoint=*/false);
            CHECK(!r_comp.ok, "/v1/completions must reject system_prompt_sha256 even for sha256(\"\")");
            tqserve::serve_options().mongrel_kv = saved;
        }

        // [P0-1] Nemotron-H CHSP conv_state transpose [hist, d_conv_ch] -> [d_conv_ch, hist] exact check.
        {
            // hist = 3, d_conv_ch = 2: tap-major [[1,2],[3,4],[5,6]] -> channel-major [[1,3,5],[2,4,6]].
            const std::vector<float> tap_major = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
            std::vector<float> ch_major;
            const auto terr = transpose_chsp_conv_to_channel_major(tap_major, 3u, 2u, ch_major);
            const std::vector<float> expected = {1.0f, 3.0f, 5.0f, 2.0f, 4.0f, 6.0f};
            CHECK(terr.ok() && ch_major == expected, "CHSP conv_state transpose [hist, ch] -> [ch, hist] mismatch");
        }

        // Thinking-by-default server (reasoning=true) MUST force req.thinking == false when
        // mongrel_kv is attached without an explicit caller thinking request!
        const auto r_default_think = tqserve::parse_request(
            std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_base64":")") + valid_b64 + R"("}})",
            64, "", true, /*reasoning=*/true);
        CHECK(r_default_think.ok && !r_default_think.thinking && r_default_think.mongrel_kv.has_value(),
              "thinking-by-default server must force thinking=false when mongrel_kv is attached: %s",
              r_default_think.error.c_str());

        // Omitting system message against a system-prompt-bound signed page MUST fail closed
        // (both with no digest and with a spoofed mongrel_kv.system_prompt_sha256)!
        {
            const auto saved = tqserve::serve_options().mongrel_kv;
            auto & mk = tqserve::serve_options().mongrel_kv;
            mk = MongrelKvConfig::disabled();
            mk.allowed_page_dirs.push_back(cdir.string());
            const std::string key = "mongrelkv-conformance-bundle-key";
            mk.hmac_key.assign(key.begin(), key.end());

            const auto bm_json = tqllm::parse_json(read_text(cdir / "security/bound_page.manifest.json"));
            const std::string manifest_sys_sha = bm_json.get("system_prompt_sha256")->str;

            const auto r_omit = tqserve::parse_request(
                R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":"security/bound_page.mkkv"}})",
                64, "", true);
            CHECK(!r_omit.ok, "omitting system message against system-prompt-bound manifest must fail closed");

            mk.expected_system_prompt_sha256 = manifest_sys_sha;
            mk.require_system_prompt_sha256 = true;
            const auto r_spoof = tqserve::parse_request(
                std::string(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_path":"security/bound_page.mkkv","system_prompt_sha256":")") + manifest_sys_sha + R"("}})",
                64, "", true);
            CHECK(!r_spoof.ok, "spoofed mongrel_kv.system_prompt_sha256 with omitted system message must fail closed");

            tqserve::serve_options().mongrel_kv = saved;
        }
    }

    // 6d-2. Hardened --mongrel-kv-hmac-key-file permissions/symlink + startup policy validation.
    {
        MongrelKvConfig orphan = MongrelKvConfig::disabled();
        orphan.require_manifest = true;
        CHECK(!orphan.validate_startup_policy().ok(),
              "policy flags without --enable-mongrel-kv-dir or --allow-mongrel-kv-inline must fail closed");
#if !defined(_WIN32)
        const fs::path ktmp = fs::temp_directory_path() / ("tqllm_hmac_key_test_" + std::to_string(::getpid()));
        fs::create_directories(ktmp);
        const fs::path kfile = ktmp / "hmac.key";
        { std::ofstream ofs(kfile, std::ios::binary); ofs << "secret-hmac-key\n"; }
        ::chmod(kfile.c_str(), 0644);
        MongrelKvConfig kcfg;
        CHECK(!kcfg.load_hmac_key_file(kfile.string()).ok(), "0644 HMAC key file must fail closed");
        ::chmod(kfile.c_str(), 0600);
        CHECK(kcfg.load_hmac_key_file(kfile.string()).ok() && kcfg.hmac_key.size() == 15u,
              "0600 HMAC key file must succeed");
        const fs::path klink = ktmp / "hmac_link.key";
        fs::create_symlink(kfile, klink);
        CHECK(!kcfg.load_hmac_key_file(klink.string()).ok(), "symlink HMAC key file must fail closed");
        fs::remove_all(ktmp);
#endif
    }

    // 6e. ConversationStateStore entity/salt isolation: standard caller cannot take MongrelKV-isolated state.
    {
        auto store = make_state_store("local", StateStoreOptions{4, 0, 0, nullptr});
        StateBlob blob;
        blob.meta.conv = 42;
        blob.meta.positions = 4;
        blob.meta.entity = "mongrelkv:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        CHECK(store->put(std::move(blob)) == ConversationStateStore::Put::Stored, "store put failed");
        CHECK(store->take(42, "") == nullptr, "unpartitioned caller must not take MongrelKV state");
        CHECK(store->take(42, mongrelkv_escape_standard_cache_salt("mongrelkv:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")) == nullptr,
              "escaped spoofed caller must not take MongrelKV state");
        CHECK(store->take(42, "mongrelkv:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa") != nullptr,
              "matching MongrelKV salt must take state");
    }
}

void test_hybrid_audit_fixes_and_page_store(const fs::path & cdir) {
    // 7a. Non-Bolt 24-layer pure full-attention model MUST accept canonical `full_0_23` MKKV v2
    //     without hardcoded Bolt `{5,11,17,23}` rejections!
    {
        const uint32_t n_tokens = 2u;
        const uint16_t n_kv_heads = 2u;
        const uint32_t head_dim = 64u;
        const size_t elems = size_t(n_tokens) * n_kv_heads * head_dim;
        std::vector<MkkvExportLayer> ex_layers(24);
        MkkvTargetContract full_contract;
        full_contract.context_length = 4096;
        full_contract.is_recurrent_model = false;
        full_contract.layers.resize(24);
        for (uint16_t li = 0; li < 24; ++li) {
            ex_layers[li].layer_id = li;
            ex_layers[li].is_global = ((li % 6u) == 5u);  // canonical MKKV wire bit
            ex_layers[li].head_dim = head_dim;
            ex_layers[li].quant = MongrelKvQuant::Bf16;
            ex_layers[li].k_f32.assign(elems, 0.25f);
            ex_layers[li].v_f32.assign(elems, -0.125f);
            auto & tc = full_contract.layers[li];
            tc.layer_id = li;
            tc.is_global = true;  // pure full-attention model: every layer is full!
            tc.has_kv = true;
            tc.n_kv_heads = n_kv_heads;
            tc.head_dim = head_dim;
            tc.rope_style = MongrelKvRopeStyle::NeoX;
            tc.rope_dim = head_dim;
            tc.rope_base = 1000000.0;
        }
        std::vector<uint8_t> wire;
        CHECK(encode_mkkv_page(0 /* MK_SCOPE_FULL_0_23 */, true, MongrelKvQuant::Bf16,
                               n_tokens, n_kv_heads, ex_layers, false, wire).ok(),
              "encode full_0_23 MKKV v2 failed");
        MongrelKvConfig cfg = MongrelKvConfig::disabled();
        cfg.allow_inline_pages = true;
        MongrelKvLoadRequest lr;
        lr.has_inline_page = true;
        lr.inline_page_bytes = wire;
        lr.pos_offset = 4;
        MongrelKvVerifiedPage vp;
        CHECK(load_and_verify_mongrel_kv(cfg, lr, vp).ok(), "verify full_0_23 MKKV v2 failed");
        MkkvHydrationPlan plan;
        CHECK(plan_mkkv_hydration(vp, full_contract, plan).ok(),
              "non-Bolt pure full-attention model must accept full_0_23 MKKV v2");
        CHECK(plan.layers.size() == 24u && plan.skipped_swa_layers.empty(),
              "pure full-attention full_0_23 must cover all 24 layers with zero skipped SWA");
    }

    // 7b. Bolt `fa_plus_22` (4 globals + SWA layer 22) stages cleanly at pos_offset=0 with
    //     19 skipped SWA layers (and NOT layer 22!), failing closed on pos_offset > 0!
    {
        const auto fa22_bytes = read_bytes(cdir / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
        MkkvTargetContract bolt_c;
        bolt_c.context_length = 4096;
        bolt_c.layers.resize(24);
        for (uint16_t li = 0; li < 24; ++li) {
            auto & tc = bolt_c.layers[li];
            tc.layer_id = li;
            tc.is_global = ((li % 6u) == 5u);
            tc.has_kv = true;
            tc.n_kv_heads = 2;
            tc.head_dim = tc.is_global ? 512 : 256;
            tc.rope_style = tc.is_global ? MongrelKvRopeStyle::Gemma4Proportional : MongrelKvRopeStyle::NeoX;
            tc.rope_dim = tc.is_global ? 128 : 256;
            tc.rope_base = tc.is_global ? 1000000.0 : 10000.0;
        }
        MongrelKvConfig cfg = MongrelKvConfig::disabled();
        cfg.allow_inline_pages = true;
        MongrelKvLoadRequest lr0;
        lr0.has_inline_page = true;
        lr0.inline_page_bytes = fa22_bytes;
        lr0.pos_offset = 0;
        MongrelKvVerifiedPage vp0;
        CHECK(load_and_verify_mongrel_kv(cfg, lr0, vp0).ok(), "load fa_plus_22 failed");
        MkkvHydrationPlan plan0;
        CHECK(plan_mkkv_hydration(vp0, bolt_c, plan0).ok(), "fa_plus_22 must stage at pos_offset=0");
        CHECK(plan0.layers.size() == 5u && plan0.skipped_swa_layers.size() == 19u,
              "fa_plus_22 must stage 5 layers and skip strictly 19 uncovered SWA layers");
        const bool l22_skipped = std::find(plan0.skipped_swa_layers.begin(),
                                           plan0.skipped_swa_layers.end(), 22u) != plan0.skipped_swa_layers.end();
        CHECK(!l22_skipped, "fa_plus_22 must NOT mark injected SWA layer 22 as skipped");

        lr0.pos_offset = 4;
        MongrelKvVerifiedPage vp4;
        CHECK(load_and_verify_mongrel_kv(cfg, lr0, vp4).ok(), "load fa_plus_22 pos_offset=4 failed");
        MkkvHydrationPlan plan4;
        CHECK(!plan_mkkv_hydration(vp4, bolt_c, plan4).ok(), "fa_plus_22 must fail closed on non-zero pos_offset");
    }

    // 7c. Qwen4 GDN HF <-> GGUF V-head & conv V-channel permutation round-trip (`nk=2, nv=4`).
    {
        const uint32_t nk = 2, nv = 4, dk = 4, dv = 4, taps = 3;
        std::vector<float> st_hf(nv * dv * dk);
        for (size_t i = 0; i < st_hf.size(); ++i) st_hf[i] = float(i + 1);
        std::vector<float> st_gguf, st_rt;
        CHECK(permute_gdn_state_v_heads(st_hf, nk, nv, dv * dk, true, st_gguf).ok(), "gdn state hf->gguf failed");
        // HF head 1 (qh=0, v=1) -> GGUF head 2 (v=1, qh=0)
        CHECK(st_gguf[2u * dv * dk] == st_hf[1u * dv * dk], "gdn state V-head mapping mismatch");
        CHECK(permute_gdn_state_v_heads(st_gguf, nk, nv, dv * dk, false, st_rt).ok() && st_rt == st_hf,
              "gdn state round-trip must be bit-exact");

        const size_t qk_ch = 2u * nk * dk;
        const size_t row_ch = qk_ch + nv * dv;
        std::vector<float> cv_hf(taps * row_ch);
        for (size_t i = 0; i < cv_hf.size(); ++i) cv_hf[i] = float(i + 10);
        std::vector<float> cv_gguf, cv_rt;
        CHECK(permute_gdn_conv_v_channels(cv_hf, taps, nk, nv, dk, dv, true, cv_gguf).ok(), "gdn conv hf->gguf failed");
        for (uint32_t t = 0; t < taps; ++t) {
            CHECK(std::memcmp(cv_gguf.data() + t * row_ch, cv_hf.data() + t * row_ch, qk_ch * sizeof(float)) == 0,
                  "gdn conv Q/K channels must remain untouched");
            CHECK(cv_gguf[t * row_ch + qk_ch + 2u * dv] == cv_hf[t * row_ch + qk_ch + 1u * dv],
                  "gdn conv V-channel mapping mismatch");
        }
        CHECK(permute_gdn_conv_v_channels(cv_gguf, taps, nk, nv, dk, dv, false, cv_rt).ok() && cv_rt == cv_hf,
              "gdn conv round-trip must be bit-exact");
    }

    // 7d. MHSP & CHSP v1/v2 encode -> decode round-trip + CHSP layer_pattern mismatch rejection!
    {
        const auto mhsp_raw = read_bytes(cdir / "positive/mhsp_v1.mhsp");
        MongrelKvConfig cfg = MongrelKvConfig::disabled();
        cfg.allow_inline_pages = true;
        MongrelKvLoadRequest lr;
        lr.has_inline_page = true;
        lr.inline_page_bytes = mhsp_raw;
        MongrelKvVerifiedPage vp;
        CHECK(load_and_verify_mongrel_kv(cfg, lr, vp).ok(), "verify mhsp_v1 failed");

        MhspTargetContract mc;
        mc.supports_mhsp = true;
        mc.context_length = 256;
        mc.vocab_size = 1000;
        mc.n_layers = 2;
        mc.n_gdn = 1;
        mc.n_qsa = 1;
        mc.qsa_kv_heads = 2;
        mc.qsa_head_dim = 64;
        mc.gdn_conv_dim = 128;
        mc.gdn_conv_kernel = 4;
        mc.gdn_n_heads = 4;
        mc.gdn_head_dim = 16;
        mc.idx_head_dim = 16;
        mc.idx_pool_stride = 2;
        mc.ple_conv_k = 3;
        mc.ple_ngram = 2;
        mc.ple_dim = 64;
        MhspHydrationPlan mplan;
        CHECK(plan_mhsp_hydration(vp, mc, mplan).ok(), "plan_mhsp_hydration failed");
        for (uint8_t rq : {uint8_t(0), uint8_t(1), uint8_t(2)}) {
            std::vector<uint8_t> enc;
            CHECK(encode_mhsp_page(mplan, mc, 32, 2, 2, 16, 0 /* F16 */, rq, enc).ok(),
                  "encode_mhsp_page failed");
            MongrelKvLoadRequest lr2;
            lr2.has_inline_page = true;
            lr2.inline_page_bytes = enc;
            MongrelKvVerifiedPage vp2;
            CHECK(load_and_verify_mongrel_kv(cfg, lr2, vp2).ok(), "verify re-encoded mhsp failed");
            MhspHydrationPlan mplan2;
            CHECK(plan_mhsp_hydration(vp2, mc, mplan2).ok(), "re-hydrate encoded mhsp failed");
            CHECK(mplan2.n_pos == mplan.n_pos && mplan2.tok_hist == mplan.tok_hist,
                  "re-encoded mhsp metadata mismatch");
        }

        const auto chsp_raw = read_bytes(cdir / "positive/chsp_v1.chsp");
        MongrelKvLoadRequest clr;
        clr.has_inline_page = true;
        clr.inline_page_bytes = chsp_raw;
        MongrelKvVerifiedPage cvp;
        CHECK(load_and_verify_mongrel_kv(cfg, clr, cvp).ok(), "verify chsp_v1 failed");

        ChspTargetContract cc;
        cc.supports_chsp = true;
        cc.context_length = 256;
        cc.n_mamba = 2;
        cc.n_attn = 1;
        cc.ssm_conv_channels = 128;
        cc.ssm_conv_kernel = 4;
        cc.ssm_n_heads = 4;
        cc.ssm_head_dim = 16;
        cc.ssm_d_state = 16;
        cc.attn_kv_heads = 2;
        cc.attn_head_dim = 64;
        cc.rope_dim = 0;
        cc.expected_layer_pattern = "BAD_PATTERN";
        ChspHydrationPlan cbad;
        CHECK(!plan_chsp_hydration(cvp, cc, cbad).ok(), "CHSP layer_pattern mismatch must fail closed");

        cc.expected_layer_pattern = "MMA";
        ChspHydrationPlan cplan;
        CHECK(plan_chsp_hydration(cvp, cc, cplan).ok(), "plan_chsp_hydration with matching pattern failed");
        for (uint8_t rq : {uint8_t(0), uint8_t(1), uint8_t(2)}) {
            std::vector<uint8_t> cenc;
            CHECK(encode_chsp_page(cplan, cc, 32, 4, 2, 64, 0 /* F16 */, rq, cenc).ok(),
                  "encode_chsp_page failed");
            MongrelKvLoadRequest clr2;
            clr2.has_inline_page = true;
            clr2.inline_page_bytes = cenc;
            MongrelKvVerifiedPage cvp2;
            CHECK(load_and_verify_mongrel_kv(cfg, clr2, cvp2).ok(), "verify re-encoded chsp failed");
            ChspHydrationPlan cplan2;
            CHECK(plan_chsp_hydration(cvp2, cc, cplan2).ok(), "re-hydrate encoded chsp failed");
            CHECK(cplan2.n_pos == cplan.n_pos && cplan2.mamba_layers.size() == 2u && cplan2.attn_layers.size() == 1u,
                  "re-encoded chsp layout mismatch");
        }
    }

    // 7e. Resident MongrelKvPageStore tenant isolation + bare `reasoning: {}` rejection!
    {
        auto & opts = tqserve::serve_options();
        const auto saved_mk = opts.mongrel_kv;
        opts.mongrel_kv = MongrelKvConfig::disabled();
        opts.mongrel_kv.allow_inline_pages = true;
        tqserve::mongrelkv_page_store().clear();

        const auto mhsp_raw = read_bytes(cdir / "positive/mhsp_v1.mhsp");
        tqserve::MongrelKvPageStore::Entry entry;
        CHECK(tqserve::mongrelkv_page_store().register_page(
                  opts.mongrel_kv, "mhsp", "tenant-a", "h1", mhsp_raw, entry).empty(),
              "register MHSP page for tenant-a failed");
        CHECK(!tqserve::mongrelkv_page_store().register_page(
                   opts.mongrel_kv, "chsp", "tenant-a", "h2", mhsp_raw, entry).empty(),
              "registering MHSP on CHSP model must fail closed");

        // Cross-tenant lookup fails closed; owning tenant succeeds; bare `reasoning: {}` fails closed!
        const auto r_x = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1"})",
            32, "", true, false, "none", nullptr, nullptr, "tenant-b");
        CHECK(!r_x.ok, "cross-tenant page_handle lookup must fail closed");

        const auto r_reason = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1","reasoning":{}})",
            32, "", true, false, "none", nullptr, nullptr, "tenant-a");
        CHECK(!r_reason.ok, "bare reasoning: {} with MongrelKV must fail closed");

        const auto r_ok = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1"})",
            32, "", true, false, "none", nullptr, nullptr, "tenant-a");
        CHECK(r_ok.ok && r_ok.mongrel_kv.has_value(), "owning tenant page_handle lookup must succeed");

        // Responses & Messages adapters MUST forward mongrel_kv_page_handle AND reject thinking/reasoning/output_config!
        std::string aerr;
        const std::string resp_ok_body = tqserve::responses_to_chat(
            R"({"input":"hi","mongrel_kv_page_handle":"h1"})", aerr);
        CHECK(aerr.empty(), "responses_to_chat with mongrel_kv_page_handle failed");
        const auto r_resp_ok = tqserve::parse_request(resp_ok_body, 32, "", true, false, "none", nullptr, nullptr, "tenant-a");
        CHECK(r_resp_ok.ok && r_resp_ok.mongrel_kv.has_value(), "Responses mongrel_kv_page_handle must pass through");

        const std::string resp_bad_body = tqserve::responses_to_chat(
            R"({"input":"hi","mongrel_kv_page_handle":"h1","reasoning":{"effort":"high"}})", aerr);
        const auto r_resp_bad = tqserve::parse_request(resp_bad_body, 32, "", true, false, "none", nullptr, nullptr, "tenant-a");
        CHECK(!r_resp_bad.ok, "Responses mongrel_kv_page_handle + reasoning effort must fail closed");

        const std::string msg_ok_body = tqserve::messages_to_chat(
            R"({"max_tokens":16,"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1"})", aerr);
        CHECK(aerr.empty(), "messages_to_chat with mongrel_kv_page_handle failed");
        const auto r_msg_ok = tqserve::parse_request(msg_ok_body, 32, "", true, false, "none", nullptr, nullptr, "tenant-a");
        CHECK(r_msg_ok.ok && r_msg_ok.mongrel_kv.has_value(), "Messages mongrel_kv_page_handle must pass through");

        const std::string msg_bad_oc = tqserve::messages_to_chat(
            R"({"max_tokens":16,"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1","output_config":{"effort":"high"}})", aerr);
        const auto r_msg_bad = tqserve::parse_request(msg_bad_oc, 32, "", true, false, "none", nullptr, nullptr, "tenant-a");
        CHECK(!r_msg_bad.ok, "Messages mongrel_kv_page_handle + output_config.effort must fail closed");

        // Extra thinking controls + non-image multimodal attachments MUST fail closed!
        for (const char * bad_json : {
                 R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1","effort_name":"xhigh"})",
                 R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1","preserve_thinking":true})",
                 R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1","thinking_token_budget":64})",
                 R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1","reasoning_max_tokens":64})",
                 R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1","output_config":"high"})",
                 R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1","thinking":{"type":"disabled","extra":true}})",
                 R"({"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":{"url":"http://x"}}]}],"mongrel_kv_page_handle":"h1"})",
                 R"({"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64"}}]}],"mongrel_kv_page_handle":"h1"})",
                 R"({"messages":[{"role":"user","content":[{"file":{"file_data":"AA=="}}]}],"mongrel_kv_page_handle":"h1"})",
             }) {
            const auto r_bad = tqserve::parse_request(bad_json, 32, "", true, false, "none", nullptr, nullptr, "tenant-a");
            CHECK(!r_bad.ok, "expected fail-closed rejection for: %s", bad_json);
        }

        // Server default_kwargs reasoning_effort MUST NOT leak into Jinja template kwargs when MongrelKV is active!
        {
            const auto def_kw = tqllm::parse_json(R"({"reasoning_effort":"high"})");
            std::string captured_eff;
            bool captured_think = true;
            tqserve::PromptRenderer probe_renderer = [&](const tqllm::Json &, const tqllm::Json *, const tqllm::Json & kw) {
                if (const auto * ef = kw.get("reasoning_effort"); ef && ef->kind == tqllm::Json::String) {
                    captured_eff = ef->str;
                }
                if (const auto * et = kw.get("enable_thinking"); et && et->kind == tqllm::Json::Bool) {
                    captured_think = (et->num != 0);
                }
                return tqserve::RenderedPrompt{"ok", {}};
            };
            const auto r_jinja = tqserve::parse_request(
                R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h1"})",
                32, "", true, true, "xhigh", &probe_renderer, &def_kw, "tenant-a");
            CHECK(r_jinja.ok && !captured_think && (captured_eff.empty() || captured_eff == "off"),
                  "default_kwargs reasoning_effort must not leak into Jinja kwargs under MongrelKV");
        }

        CHECK(!tqserve::mongrelkv_page_store().remove("tenant-b", "h1"), "cross-tenant delete must fail");
        CHECK(tqserve::mongrelkv_page_store().remove("tenant-a", "h1"), "owning tenant delete must succeed");

        opts.mongrel_kv = saved_mk;
    }
}

// ---- Test 8: Self-contained PR review regression suite (runs with or without external conformance dir) ----
void test_pr_review_regressions() {
    // 8a. Gemma 4 shared-KV consumer layer MUST inherit its SWA donor's skip mask (not index by own layer id).
    {
        // Simulate two different prefills where SWA donor layer 13 is skipped (not in sparse MKKV page),
        // consumer layer 15 has has_kv == false with kv_source == 13, and SWA donor layer 22 IS covered.
        std::vector<uint8_t> swa_skip(24, 0u);
        swa_skip[13] = 1u;  // donor 13 uncovered -> skipped; consumer 15 has swa_skip[15] == 0
        swa_skip[22] = 0u;  // donor 22 covered (e.g. fa_plus_22)
        const uint32_t swa_lo = 0u, swa_hi = 64u, n_swa = 512u;

        // First continuation token at pos = 64 right after injected prefix [0, 64):
        // Donor 13 clamps to valid_post = 1; consumer 15 sharing donor 13 MUST ALSO clamp to 1!
        CHECK(gemma4_effective_swa_window(true, n_swa, 13u, swa_skip, swa_lo, swa_hi, 64u) == 1,
              "uncovered SWA donor 13 must clamp to valid_post=1 at pos=64");
        CHECK(gemma4_effective_swa_window(true, n_swa, 13u, swa_skip, swa_lo, swa_hi, 67u) == 4,
              "consumer layer 15 sharing uncovered donor 13 must clamp to valid_post=4 at pos=67");
        // Covered SWA donor 22 (and any consumer sharing donor 22) keeps full SWA window.
        CHECK(gemma4_effective_swa_window(true, n_swa, 22u, swa_skip, swa_lo, swa_hi, 64u) == 512,
              "covered SWA donor 22 must keep full n_swa window");
        // Global attention layer ignores SWA windowing.
        CHECK(gemma4_effective_swa_window(false, n_swa, 5u, swa_skip, swa_lo, swa_hi, 64u) == 0,
              "global attention layer must return swa_win=0");
    }

    // 8b. Qwen4 explicit speculation disable flag: req_drafts=0 means auto; disable_spec=true forces 0.
    {
        tqllm::flashnext::LiveDraftWindow live;
        auto noop_min = [](int &) {};
        CHECK(tqllm::flashnext::agree_split_drafts(false, false, 0, 4, live, true, noop_min, false) == 4,
              "req_drafts=0 without disable_spec should keep automatic base_drafts=4");
        CHECK(tqllm::flashnext::agree_split_drafts(false, false, 0, 4, live, true, noop_min, true) == 0,
              "disable_spec=true must force drafts=0 when req_drafts=0");
        CHECK(tqllm::flashnext::agree_split_drafts(false, false, 3, 4, live, true, noop_min, true) == 0,
              "disable_spec=true must force drafts=0 even when req_drafts>0");
    }

    // 8c. Qwen4 parked ConversationStateStore salt/entity isolation.
    {
        StateStoreOptions o;
        o.spaces = 4;
        auto store = make_state_store("local", o);
        StateBlob b;
        b.meta.conv = 42;
        b.meta.positions = 8;
        b.meta.tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        b.meta.layout = "test";
        b.meta.entity = "salt-a";
        CHECK(store->put(std::move(b)) == ConversationStateStore::Put::Stored, "park put failed");
        CHECK(store->take(42, "salt-b") == nullptr, "cross-salt parked state take must be denied");
        CHECK(store->take(42, "") == nullptr, "unsalted take of salted parked state must be denied");
        auto own = store->take(42, "salt-a");
        CHECK(own != nullptr && own->meta.conv == 42, "owning salt take must succeed");
    }

    // 8d. Nemotron-H engine-built CHSP contract agrees with canonical wire patterns ("MMA", "MM*", "M-M*E")
    //     and never emits non-wire 'P' for folded MTP blocks.
    {
        NemotronHHparams hp;
        hp.n_layer_trunk = 5;
        hp.n_layer_all = 6;
        hp.n_mamba_layers = 2;
        hp.n_attn_layers = 1;
        hp.n_head_kv = {0, 0, 0, 2, 0, 2};
        hp.n_embd_head_k = 64;
        hp.ssm_d_inner = 64;
        hp.ssm_d_conv = 4;
        hp.ssm_n_head = 4;
        hp.ssm_head_dim = 16;
        hp.ssm_d_state = 16;
        hp.ssm_n_group = 2;
        hp.layer_types = {
            NemotronHLayerType::Mamba2,
            NemotronHLayerType::DenseMlp,
            NemotronHLayerType::Mamba2,
            NemotronHLayerType::Attention,
            NemotronHLayerType::MoE,
            NemotronHLayerType::MtpFolded,
        };
        const ChspTargetContract cc = nemotron_h_build_chsp_contract(hp, 256);
        CHECK(cc.expected_layer_pattern == "M-M*E",
              "expected engine CHSP pattern 'M-M*E', got '%s'", cc.expected_layer_pattern.c_str());
        CHECK(cc.expected_layer_pattern.find('P') == std::string::npos,
              "MtpFolded 'P' must never appear in CHSP contract pattern");
        CHECK(chsp_layer_pattern_matches("MMA", cc.expected_layer_pattern), "compact MMA must match M-M*E");
        CHECK(chsp_layer_pattern_matches("MM*", cc.expected_layer_pattern), "compact MM* must match M-M*E");
        CHECK(chsp_layer_pattern_matches("M-M*E", cc.expected_layer_pattern), "exact M-M*E must match");
        CHECK(chsp_layer_pattern_matches("M-MAE", cc.expected_layer_pattern), "normalized M-MAE must match M-M*E");
        CHECK(!chsp_layer_pattern_matches("MAM", cc.expected_layer_pattern), "wrong stateful order MAM must fail");
        CHECK(!chsp_layer_pattern_matches("M-M*EP", cc.expected_layer_pattern), "invalid wire char P must fail");
        CHECK(!chsp_layer_pattern_matches("BAD_PATTERN", cc.expected_layer_pattern), "garbage pattern must fail");

        // End-to-end encode + hydrate using the engine-built contract.
        ChspHydrationPlan src;
        src.n_pos = 4;
        src.tmax = 256;
        src.rope_dim = 0;
        const size_t conv_n = size_t(hp.ssm_d_conv - 1u) * size_t(hp.ssm_conv_channels());
        const size_t ssm_n = size_t(hp.ssm_n_head) * size_t(hp.ssm_head_dim) * size_t(hp.ssm_d_state);
        for (uint32_t m = 0; m < 2; ++m) {
            ChspStagedMambaLayer ml;
            ml.mamba_idx = m;
            ml.conv_state.assign(conv_n, 0.25f);
            ml.ssm_state.assign(ssm_n, -0.5f);
            src.mamba_layers.push_back(std::move(ml));
        }
        ChspStagedAttnLayer al;
        al.attn_idx = 0;
        al.k_f32.assign(size_t(src.n_pos) * 2u * 64u, 0.125f);
        al.v_f32.assign(size_t(src.n_pos) * 2u * 64u, -0.125f);
        src.attn_layers.push_back(std::move(al));
        src.last_hidden.assign(128u, 0.0f);
        std::vector<uint8_t> chsp_wire;
        CHECK(encode_chsp_page(src, cc, 128, 4, 2, 64, 0, 0, chsp_wire).ok(),
              "encode_chsp_page with engine-built contract failed");
        MongrelKvConfig cfg = MongrelKvConfig::disabled();
        cfg.allow_inline_pages = true;
        MongrelKvLoadRequest lreq;
        lreq.has_inline_page = true;
        lreq.inline_page_bytes = chsp_wire;
        MongrelKvVerifiedPage vp;
        CHECK(load_and_verify_mongrel_kv(cfg, lreq, vp).ok(), "verify engine-contract CHSP page failed");
        ChspHydrationPlan dst;
        CHECK(plan_chsp_hydration(vp, cc, dst).ok(), "hydrate engine-contract CHSP page failed");
        CHECK(dst.n_pos == 4 && dst.mamba_layers.size() == 2 && dst.attn_layers.size() == 1,
              "hydrated engine-contract CHSP geometry mismatch");
    }

    // 8e. Noexcept cleanup guard: destructor must never throw even if a mock clear_mongrel_kv throws.
    {
        struct ThrowingMockModel {
            int clears = 0;
            void clear_mongrel_kv(int) {
                ++clears;
                throw std::runtime_error("simulated cuda error during cleanup");
            }
        };
        static_assert(std::is_nothrow_destructible_v<tqserve::MongrelKvSingleSlotGuard<ThrowingMockModel>>,
                      "MongrelKvSingleSlotGuard destructor must be noexcept");
        static_assert(noexcept(std::declval<tqllm::Model &>().clear_mongrel_kv(0)),
                      "Model::clear_mongrel_kv must be noexcept");
        ThrowingMockModel mock;
        {
            tqserve::MongrelKvSingleSlotGuard<ThrowingMockModel> g{mock, true};
        }
        CHECK(mock.clears == 1, "guard destructor must invoke clear_mongrel_kv once without terminating");
    }

    // 8f. tqserve::prepare() clamps max_tokens accounting for hydrated MongrelKV prefix tokens.
    {
        tqllm::Tokenizer tok;
        tqserve::ChatRequest req;
        req.prompt_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        req.max_tokens = 32768;
        MongrelKvVerifiedPage vp;
        vp.format = MongrelKvFormat::Mhsp;
        vp.pos_offset = 0;
        vp.n_tokens = 128;
        req.mongrel_kv = vp;

        tqserve::DecodeResult res;
        uint32_t count = 0;
        (void) tqserve::prepare(tok, req, 2048u, res, count, nullptr, 0u, nullptr);
        CHECK(res.error.empty(), "prepare with 128-tok prefix + 20-tok suffix in 2048 ctx must succeed: %s", res.error.c_str());
        // reserve=64 -> count = 2048 - 64 - (128 + 20) = 1836; engine check: 148 + 1836 + 16 = 2000 <= 2048!
        CHECK(count == 1836u, "expected clamped count=1836, got %u", count);
        CHECK(vp.n_tokens + req.prompt_ids.size() + count + 16u <= 2048u,
              "clamped count must satisfy engine slot_context check");

        // Oversized prefix + suffix + reserve >= context must fail closed at admission.
        req.mongrel_kv->n_tokens = 1970;
        tqserve::DecodeResult res_over;
        uint32_t count_over = 0;
        (void) tqserve::prepare(tok, req, 2048u, res_over, count_over, nullptr, 0u, nullptr);
        CHECK(!res_over.error.empty(), "oversized hydrated prefix + suffix must fail closed in prepare()");
    }

    // 8g. Auto-generated page handles in MongrelKvPageStore must never overwrite an explicitly registered handle.
    {
        tqserve::MongrelKvPageStore store;
        MongrelKvConfig cfg = MongrelKvConfig::disabled();
        cfg.allow_inline_pages = true;

        // Build two distinct valid minimal MKKV v1 pages in memory (zero external fixture dependency).
        auto make_mkkv = [&](float val) {
            MkkvExportLayer l;
            l.layer_id = 23;
            l.is_global = true;
            l.head_dim = 64;
            l.quant = MongrelKvQuant::Bf16;
            l.k_f32.assign(2u * 64u, val);
            l.v_f32.assign(2u * 64u, -val);
            std::vector<uint8_t> out;
            CHECK(encode_mkkv_page(3, false, MongrelKvQuant::Bf16, 2, 1, {l}, false, out).ok(), "encode_mkkv_page failed");
            return out;
        };
        const auto p1 = make_mkkv(0.5f);
        const auto p2 = make_mkkv(1.25f);
        tqserve::MongrelKvPageStore::Entry e_explicit, e_auto, e_check;
        CHECK(store.register_page(cfg, "mkkv", "t1", "mkp_0000000000000001", p1, e_explicit).empty(),
              "explicit register of mkp_0000000000000001 failed");
        CHECK(store.register_page(cfg, "mkkv", "t1", "", p2, e_auto).empty(),
              "auto register failed");
        CHECK(e_auto.handle != "mkp_0000000000000001",
              "auto-generated handle collided with explicit mkp_0000000000000001");
        CHECK(store.lookup("t1", "mkp_0000000000000001", e_check) && e_check.sha256 == e_explicit.sha256,
              "explicit mkp_0000000000000001 was overwritten by auto-generated handle");
        CHECK(store.lookup("t1", e_auto.handle, e_check) && e_check.sha256 == e_auto.sha256,
              "auto-generated handle lookup failed");
    }

    // 8h. Gemma 4 chunked suffix prefill k_min_pos helper (gemma4_effective_swa_min_pos).
    {
        std::vector<uint8_t> skip(24, 0u);
        skip[13] = 1u;  // skipped SWA donor shared by layer 15
        CHECK(gemma4_effective_swa_min_pos(true, 13u, skip, 0u, 7368u, 7368u) == 7368,
              "skipped SWA donor/consumer must clamp k_min_pos to swa_skip_hi during chunked prefill");
        CHECK(gemma4_effective_swa_min_pos(true, 13u, skip, 0u, 7368u, 7752u) == 7368,
              "skipped SWA donor/consumer must preserve k_min_pos across decode");
        CHECK(gemma4_effective_swa_min_pos(false, 23u, skip, 0u, 7368u, 7368u) == 0,
              "global layer must never clamp k_min_pos");
        CHECK(gemma4_effective_swa_min_pos(true, 12u, skip, 0u, 7368u, 7368u) == 0,
              "unskipped SWA donor must return k_min_pos=0");
    }

    // 8i. Zero behavior change when MongrelKV is off: empty/non-text cache_salt ignored and zero engine calls.
    {
        const auto saved_opts = tqserve::serve_options();
        struct OptsRestore { tqserve::ServeOptions orig; ~OptsRestore() { tqserve::serve_options() = orig; } } restore{saved_opts};
        tqserve::serve_options().mongrel_kv = MongrelKvConfig::disabled();
        const auto empty_cs = tqserve::parse_request(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}],"cache_salt":""})", 64, "", true);
        CHECK(empty_cs.ok && empty_cs.cache_salt.empty(), "empty cache_salt must be ignored when feature is off");
        const auto int_cs = tqserve::parse_request(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}],"cache_salt":42})", 64, "", true);
        CHECK(int_cs.ok && int_cs.cache_salt.empty(), "non-text cache_salt must be ignored when feature is off");

        struct CountingModel {
            int clears = 0, salts = 0;
            bool supports_mongrel_kv() const { return true; }
            bool prompt_cache_enabled() const { return true; }
            void clear_mongrel_kv(int) noexcept { ++clears; }
            void set_cache_salt(int, const std::string &) { ++salts; }
            std::string inject_mongrel_kv(int, const MongrelKvVerifiedPage &) { return {}; }
        } cm;
        tqserve::single_slot_active_salt().clear();
        tqserve::MongrelKvSingleSlotGuard<CountingModel> guard{cm, false};
        bool matches = false;
        std::string err;
        CHECK(tqserve::mongrelkv_prepare_single_slot(cm, empty_cs, guard, matches, err),
              "fast-path single-slot prepare failed: %s", err.c_str());
        CHECK(matches && !guard.active && cm.clears == 0 && cm.salts == 0,
              "standard request must not invoke clear_mongrel_kv or set_cache_salt (clears=%d salts=%d)", cm.clears, cm.salts);
    }

    // 8j. Long-document support (> 256 MiB expanded FP32): 13,521-token Gemma 4 E4B-shaped 4-global-layer INT4 page.
    if constexpr (sizeof(size_t) > 4u) {
        constexpr uint32_t kLongTokens = 13521u;
        constexpr uint16_t kKvHeads = 2u;
        constexpr uint32_t kHeadDim = 512u;
        const size_t n_el = static_cast<size_t>(kLongTokens) * kKvHeads * kHeadDim;
        const uint16_t global_ids[4] = {5u, 11u, 17u, 23u};
        std::vector<MkkvExportLayer> layers;
        layers.reserve(4);
        for (uint16_t lid : global_ids) {
            MkkvExportLayer el;
            el.layer_id = lid;
            el.is_global = true;
            el.head_dim = kHeadDim;
            el.quant = MongrelKvQuant::Int4Group32;
            el.k_f32.assign(n_el, 0.25f);
            el.v_f32.assign(n_el, -0.25f);
            layers.push_back(std::move(el));
        }
        std::vector<uint8_t> wire;
        const auto enc_err = encode_mkkv_page(
            4u, /*version2_mixed=*/false, MongrelKvQuant::Int4Group32,
            kLongTokens, kKvHeads, layers, /*strict_bolt_geometry=*/false, wire);
        CHECK(enc_err.ok(), "13521-tok INT4 MKKV encode must exceed old 256 MiB expanded-FP32 limit: %s", enc_err.message.c_str());

        const fs::path tmp = fs::temp_directory_path() / "tqllm_mk_long_doc_test";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);
        CHECK(tqserve::mongrelkv_write_confined_page(tmp.string(), "long_13521.mkkv", wire).empty(),
              "confined export write failed for 13521-tok page");

        MongrelKvConfig cfg = MongrelKvConfig::disabled();
        cfg.allowed_page_dirs.push_back(tmp.string());
        MongrelKvLoadRequest lreq;
        lreq.page_path = "long_13521.mkkv";
        MongrelKvVerifiedPage vp;
        const auto lerr = load_and_verify_mongrel_kv(cfg, lreq, vp);
        CHECK(lerr.ok() && vp.n_tokens == kLongTokens,
              "13521-tok INT4 MKKV disk load failed: %s", lerr.message.c_str());
        fs::remove_all(tmp, ec);
    }

    // 8k. Page exporter request parsing and confined filename validation.
    {
        tqllm::Tokenizer tok;
        MongrelKvConfig cfg = MongrelKvConfig::disabled();
        cfg.allowed_page_dirs.push_back("/tmp");
        cfg.allow_export = true;
        tqserve::MongrelKvExportSpec spec;
        auto noop_render = [](const tqllm::Json &, std::string & e) -> std::vector<uint32_t> { e = "unused"; return {}; };
        const std::string ok_err = tqserve::mongrelkv_parse_export_request(
            R"({"prompt_ids":[1,2,3,4],"quant":"int4","scope":"global_only","output_path":"doc1.mkkv"})",
            cfg, "", tok, noop_render, spec);
        CHECK(ok_err.empty() && spec.tokens.size() == 4u && spec.opts.global_only &&
              spec.opts.quant == MongrelKvQuant::Int4Group32 && spec.output_path == "doc1.mkkv",
              "valid export request failed: %s", ok_err.c_str());
        for (const char * bad_name : {"../escape.mkkv", "sub/file.mkkv", ".hidden.mkkv", ""}) {
            CHECK(!tqserve::mongrelkv_valid_export_filename(bad_name),
                  "unsafe export filename should be rejected: %s", bad_name);
        }
        cfg.allow_export = false;
        const std::string dis_err = tqserve::mongrelkv_parse_export_request(
            R"({"prompt_ids":[1,2],"output_path":"doc1.mkkv"})", cfg, "", tok, noop_render, spec);
        CHECK(!dis_err.empty() && dis_err.find("mongrel_kv_disabled") != std::string::npos,
              "disk export without --allow-mongrel-kv-export must fail closed");
    }

    // 8l. Qwen4 MHSP QSA indexer import mapping, prefill drafter gating, and sample fixture verification.
    {
        // Post-RMSNorm/post-RoPE MHSP pooled keys must map to normalized_, never pre-norm pooled_.
        const auto qsa_ok = mhsp_qsa_import_args(true, 128u, 512, 4);
        CHECK(qsa_ok.normalized_blocks == 128 && !qsa_ok.pass_pooled && qsa_ok.pass_normalized,
              "MHSP QSA import must place pooled keys in normalized_ with normalized_blocks=128");
        const auto qsa_empty = mhsp_qsa_import_args(false, 128u, 512, 4);
        CHECK(qsa_empty.normalized_blocks == 0 && !qsa_empty.pass_pooled && !qsa_empty.pass_normalized,
              "missing MHSP pooled keys must keep normalized_blocks=0");
        const auto qsa_clamp = mhsp_qsa_import_args(true, 200u, 512, 4);
        CHECK(qsa_clamp.normalized_blocks == 128 && !qsa_clamp.pass_pooled && qsa_clamp.pass_normalized,
              "MHSP QSA import must clamp normalized_blocks to n_pos / pool_stride");

        // MHSP suffix prefill must disable both MTP catch-up and DFlash2 capture/inject.
        CHECK(!mhsp_prefill_uses_mtp(true, true, 4, false), "mk_active must disable MTP prefill catch-up");
        CHECK(mhsp_prefill_uses_mtp(false, true, 4, false), "non-MHSP prefill must preserve MTP catch-up");
        CHECK(!mhsp_prefill_uses_mtp(false, true, 4, true), "self_spec must keep MTP prefill disabled");
        CHECK(!mhsp_prefill_uses_dflash(true, true), "mk_active must disable DFlash2 prefill capture/inject");
        CHECK(mhsp_prefill_uses_dflash(false, true), "non-MHSP prefill must preserve DFlash2 capture/inject");
        CHECK(!mhsp_prefill_uses_dflash(false, false), "non-MHSP non-DFlash request must stay false");

        // Verify tracked Qwen4 sample prompt and manifest stay in sync.
        const fs::path sample_dir = fs::path(__FILE__).parent_path().parent_path() / "tools" / "mongrelkv";
        const fs::path manifest_path = sample_dir / "qwen4_sample.json";
        const fs::path prompt_path = sample_dir / "qwen4_sample_prompt.txt";
        if (fs::exists(manifest_path) && fs::exists(prompt_path)) {
            const Json mf = parse_json(read_text(manifest_path));
            const auto pbytes = read_bytes(prompt_path);
            const auto * pnode = mf.get("prompt");
            CHECK(pnode && pnode->kind == Json::Object, "qwen4_sample.json missing prompt object");
            if (pnode && pnode->kind == Json::Object) {
                const auto * psha = pnode->get("sha256");
                const auto * psize = pnode->get("bytes");
                CHECK(psha && psha->kind == Json::String &&
                          psha->str == mongrelkv_sha256_hex(pbytes.data(), pbytes.size()),
                      "qwen4_sample_prompt.txt sha256 mismatch with qwen4_sample.json");
                CHECK(psize && psize->kind == Json::Number &&
                          static_cast<size_t>(psize->num) == pbytes.size(),
                      "qwen4_sample_prompt.txt byte length mismatch with qwen4_sample.json");
            }
            const auto * checks = mf.get("checks");
            CHECK(checks && checks->kind == Json::Array && checks->arr.size() >= 4u,
                  "qwen4_sample.json must include the 3 short checks plus the >2048-token QSA long-suffix check");
            if (checks && checks->kind == Json::Array) {
                bool saw_long_qsa = false;
                for (const auto & ch : checks->arr) {
                    if (ch.kind != Json::Object) continue;
                    const auto * mt = ch.get("min_total_tokens");
                    const auto * ae = ch.get("appendix_entries");
                    const auto * asha = ch.get("appendix_sha256");
                    if (mt && mt->kind == Json::Number && mt->num > 2048.0 &&
                        ae && ae->kind == Json::Number && ae->num > 0.0 &&
                        asha && asha->kind == Json::String && asha->str.size() == 64u) {
                        saw_long_qsa = true;
                    }
                }
                CHECK(saw_long_qsa, "qwen4_sample.json missing >2048-token QSA long-suffix check metadata");
            }
            // Optional end-to-end host parser/planner check when a real Qwen4 .mhsp file is supplied.
            if (const char * mhsp_env = std::getenv("TQLLM_QWEN4_SAMPLE_MHSP"); mhsp_env && *mhsp_env) {
                const fs::path mhsp_path = fs::canonical(mhsp_env);
                MongrelKvConfig cfg = MongrelKvConfig::disabled();
                cfg.allowed_page_dirs.push_back(mhsp_path.parent_path().string());
                MongrelKvLoadRequest lreq;
                lreq.page_path = mhsp_path.filename().string();
                MongrelKvVerifiedPage vp;
                const auto lerr = load_and_verify_mongrel_kv(cfg, lreq, vp);
                CHECK(lerr.ok() && vp.format == MongrelKvFormat::Mhsp && vp.n_tokens == 512u,
                      "real Qwen4 sample MHSP load failed: %s", lerr.message.c_str());
                if (lerr.ok()) {
                    MhspTargetContract c;
                    c.supports_mhsp = true;
                    c.context_length = 8192u;
                    c.vocab_size = 248320u;
                    c.n_layers = 40u;
                    c.n_qsa = 10u;
                    c.n_gdn = 30u;
                    c.qsa_kv_heads = 2u;
                    c.qsa_head_dim = 256u;
                    c.gdn_conv_dim = 8192u;
                    c.gdn_conv_kernel = 4u;
                    c.gdn_n_heads = 32u;
                    c.gdn_head_dim = 128u;
                    c.idx_head_dim = 128u;
                    c.idx_pool_stride = 4u;
                    c.ple_conv_k = 4u;
                    c.ple_ngram = 3u;
                    c.ple_dim = 8192u;
                    c.layer_types.assign(40u, 1u);
                    c.slot_indices.resize(40u);
                    for (uint32_t l = 0; l < 40u; ++l) {
                        c.slot_indices[l] = l;
                        if ((l % 4u) == 3u) c.layer_types[l] = 2u;
                    }
                    MhspHydrationPlan plan;
                    const auto perr = plan_mhsp_hydration(vp, c, plan);
                    CHECK(perr.ok() && plan.n_pos == 512u && plan.layers.size() == 40u &&
                              plan.has_ple && plan.ple_index == 1u && plan.tok_hist.size() == 512u,
                          "real Qwen4 sample MHSP hydration plan failed: %s", perr.message.c_str());
                }
            }
        }
    }
}

// ---- Test 9: Fast-load bit-exact parity (CRC32, SHA-256, direct-to-BF16, chunked RoPE, hybrid, rejection) ----
void test_fast_load_parity_and_rejection() {
    // 9a. CRC32 & SHA-256 bit-exact parity vs canonical <mongrelkv.h> (lengths 0..257, streaming, 3 MiB parallel).
    {
        std::mt19937 rng(1337u);
        std::vector<uint8_t> buf(300u);
        for (auto & b : buf) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (size_t len = 0; len <= 257u; ++len) {
            const uint8_t * ptr = buf.data() + (len % 16u);
            const size_t split = len / 3u;
            const uint32_t ref_crc = mk_crc32(ptr, len);
            CHECK(mk_fast::crc32(ptr, len) == ref_crc && mk_fast::crc32_scalar_update(0u, ptr, len) == ref_crc &&
                  mk_fast::crc32_update(mk_fast::crc32_update(0x12345678u, ptr, split), ptr + split, len - split) ==
                      mk_crc32_update(0x12345678u, ptr, len), "CRC32 mismatch at len=%zu", len);
            uint8_t r_sha[MK_SHA256_BYTES], f_sha[MK_SHA256_BYTES], sc_sha[MK_SHA256_BYTES], st_sha[MK_SHA256_BYTES];
            mk_sha256(ptr, len, r_sha); mk_fast::sha256(ptr, len, f_sha); mk_fast::sha256_scalar(ptr, len, sc_sha);
            mk_fast::Sha256 sctx; sctx.update(ptr, split); sctx.update(ptr + split, len - split); sctx.final(st_sha);
            CHECK(std::memcmp(f_sha, r_sha, MK_SHA256_BYTES) == 0 && std::memcmp(sc_sha, r_sha, MK_SHA256_BYTES) == 0 &&
                  std::memcmp(st_sha, r_sha, MK_SHA256_BYTES) == 0, "SHA-256 mismatch at len=%zu", len);
        }
        std::vector<uint8_t> big(3u * 1024u * 1024u + 19u);
        for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
        uint32_t got_crc = 0u; uint8_t got_sha[MK_SHA256_BYTES], ref_sha[MK_SHA256_BYTES];
        mk_fast::crc32_and_sha256(big.data(), big.size(), got_crc, got_sha); mk_sha256(big.data(), big.size(), ref_sha);
        CHECK(got_crc == mk_crc32(big.data(), big.size()) && std::memcmp(got_sha, ref_sha, MK_SHA256_BYTES) == 0, "3 MiB CRC32/SHA-256");
    }

    // 9b. Exhaustive F16 scale bit-pattern parity (all 65,536 uint16 values) SIMD vs scalar INT4->BF16.
    {
        uint8_t packed[16];
        for (size_t b = 0; b < 16u; ++b) packed[b] = static_cast<uint8_t>(((b * 3u + 1u) & 0x0Fu) | (((15u - b) & 0x0Fu) << 4u));
        uint16_t out_fast[32], out_scalar[32];
        for (uint32_t s = 0; s < 65536u; ++s) {
            const uint8_t s_le[2] = {static_cast<uint8_t>(s & 0xFFu), static_cast<uint8_t>((s >> 8u) & 0xFFu)};
            const mk_status_t st_f = mk_fast::mkkv_dequant_to_bf16(packed, 16u, s_le, 2u, MK_MKKV_QUANT_INT4_G32, 32u, out_fast, false);
            const mk_status_t st_s = mk_fast::mkkv_dequant_to_bf16_scalar(packed, 16u, s_le, 2u, MK_MKKV_QUANT_INT4_G32, 32u, out_scalar);
            const bool bad = ((s & 0x7C00u) == 0x7C00u);
            CHECK(st_f == st_s && (bad ? (st_f == MK_ERR_NON_FINITE) : (st_f == MK_OK)), "F16 scale status at 0x%04x", s);
            if (!bad && st_f == MK_OK) CHECK(std::memcmp(out_fast, out_scalar, sizeof(out_fast)) == 0, "F16 scale bits at 0x%04x", s);
        }
    }

    const uint16_t kGlayers[4] = {5u, 11u, 17u, 23u};
    auto build_mkkv = [&](uint32_t n_tok, uint16_t n_heads, uint32_t hdim, bool v2_mix, MongrelKvQuant q, bool half_zero) {
        const size_t n_el = static_cast<size_t>(n_tok) * n_heads * hdim;
        std::vector<MkkvExportLayer> ex(4);
        for (size_t li = 0; li < 4u; ++li) {
            ex[li].layer_id = kGlayers[li]; ex[li].is_global = true; ex[li].head_dim = hdim;
            ex[li].quant = v2_mix ? (li == 3u ? MongrelKvQuant::Int8Group32 : (li == 0u ? MongrelKvQuant::Bf16 : MongrelKvQuant::Int4Group32)) : q;
            ex[li].k_f32.assign(n_el, 0.0f); ex[li].v_f32.assign(n_el, 0.0f);
            const size_t lim = half_zero ? (n_el / 2u) : n_el;
            for (size_t i = 0; i < lim; ++i) {
                const float v = std::sin(static_cast<float>(i + li * 31u) * 0.013f) * 3.5f;
                ex[li].k_f32[i] = v; ex[li].v_f32[i] = -v * 0.5f;
            }
        }
        std::vector<uint8_t> wire;
        CHECK(encode_mkkv_page(4u, v2_mix, q, n_tok, n_heads, ex, false, wire).ok(), "encode_mkkv_page failed");
        return wire;
    };

    // 9c. Bit-exact Bf16Direct parity vs vendored <mongrelkv.h> oracle + FullHostF32AndBf16 (BF16, INT8, INT4, v2 mixed).
    {
        constexpr uint16_t kHeads = 2u; constexpr uint32_t kDim = 256u;
        MkkvTargetContract contract; contract.context_length = 4096u;
        for (uint16_t lid : kGlayers) {
            contract.layers.push_back({lid, true, true, kHeads, kDim, MongrelKvRopeStyle::Gemma4Proportional, 64u, 1000000.0, 1.0, false, 0.0, {}});
        }
        auto check_mode = [&](uint32_t n_tokens, bool v2_mixed, MongrelKvQuant q, uint32_t pos_offset) {
            const size_t n_el = static_cast<size_t>(n_tokens) * kHeads * kDim;
            const std::vector<uint8_t> wire = build_mkkv(n_tokens, kHeads, kDim, v2_mixed, q, false);
            MongrelKvConfig cfg = MongrelKvConfig::disabled(); cfg.allow_inline_pages = true;
            MongrelKvLoadRequest lr; lr.has_inline_page = true; lr.inline_page_bytes = wire; lr.pos_offset = pos_offset;
            MongrelKvVerifiedPage vp;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, vp).ok(), "load_and_verify failed");
            MkkvHydrationPlan ref_p, fast_p;
            CHECK(plan_mkkv_hydration(vp, contract, ref_p, MongrelKvStageMode::FullHostF32AndBf16).ok() &&
                  plan_mkkv_hydration(vp, contract, fast_p, MongrelKvStageMode::Bf16Direct).ok() &&
                  fast_p.layers.size() == ref_p.layers.size(), "plan hydration failed");
            // Independent oracle via vendored <mongrelkv.h>: mk_mkkv_parse + mk_mkkv_dequantize_layer + mk_f32_to_bf16_finite.
            mk_mkkv_page_t orig{};
            CHECK(mk_mkkv_parse(wire.data(), wire.size(), 0, &orig) == MK_OK && orig.n_layers == fast_p.layers.size(), "mk_mkkv_parse failed");
            mk_rope_params_t rp{}; rp.style = MK_ROPE_PROPORTIONAL; rp.head_dim = kDim; rp.rope_dim = 64u; rp.rope_base = 1000000.0; rp.freq_scale = 1.0;
            std::vector<float> ok(n_el), ov(n_el); std::vector<uint16_t> ok_bf(n_el), ov_bf(n_el);
            for (size_t li = 0; li < ref_p.layers.size(); ++li) {
                const auto & r = ref_p.layers[li]; const auto & f = fast_p.layers[li];
                CHECK(mk_mkkv_dequantize_layer(&orig, li, ok.data(), ov.data(), n_el) == MK_OK, "oracle dequant failed");
                if (pos_offset > 0u) CHECK(mk_rope_rebase_keys_f32_checked(ok.data(), n_el, static_cast<size_t>(n_tokens) * kHeads, pos_offset, &rp) == MK_OK, "oracle rope");
                for (size_t i = 0; i < n_el; ++i) CHECK(mk_f32_to_bf16_finite(ok[i], &ok_bf[i]) == MK_OK && mk_f32_to_bf16_finite(ov[i], &ov_bf[i]) == MK_OK, "oracle bf16");
                CHECK(f.k_f32.empty() && f.v_f32.empty() && f.k_bf16_bytes() == n_el * 2u && f.v_bf16_bytes() == n_el * 2u, "Bf16Direct metadata");
                CHECK(std::memcmp(f.k_bf16_raw(), r.k_bf16.data(), n_el * 2u) == 0 && std::memcmp(f.v_bf16_raw(), r.v_bf16.data(), n_el * 2u) == 0 &&
                      std::memcmp(f.k_bf16_raw(), ok_bf.data(), n_el * 2u) == 0 && std::memcmp(f.v_bf16_raw(), ov_bf.data(), n_el * 2u) == 0,
                      "Bf16Direct bit-exact mismatch layer=%zu pos_off=%u", li, pos_offset);
                const bool is_bf16 = (!v2_mixed && q == MongrelKvQuant::Bf16) || (v2_mixed && li == 0u);
                if (is_bf16 && pos_offset == 0u) CHECK(f.k_bf16.empty() && f.v_bf16.empty() && f.k_bf16_view && f.v_bf16_view, "BF16 zero-copy");
                if (is_bf16 && pos_offset > 0u) CHECK(f.v_bf16.empty() && f.v_bf16_view, "BF16 pos>0 V zero-copy");
            }
            mk_mkkv_page_free(&orig);
            if (vp.page_size() >= (1u << 20)) {
                MongrelKvVerifiedPage bad = vp; bad.page_bytes[bad.page_bytes.size() / 2u] ^= 0x80u;
                MkkvHydrationPlan bad_plan;
                const auto berr = plan_mkkv_hydration(bad, contract, bad_plan, MongrelKvStageMode::Bf16Direct);
                CHECK(!berr.ok() && berr.kind == MongrelKvErrorKind::Security, "tampered >1 MiB page must fail closed Security");
            }
        };
        for (uint32_t off : {0u, 64u}) {
            check_mode(16u, false, MongrelKvQuant::Bf16, off); check_mode(16u, false, MongrelKvQuant::Int8Group32, off);
            check_mode(16u, false, MongrelKvQuant::Int4Group32, off); check_mode(16u, true, MongrelKvQuant::Int4Group32, off);
        }
        check_mode(300u, false, MongrelKvQuant::Bf16, 0u);
        check_mode(1024u, false, MongrelKvQuant::Int4Group32, 0u);
        check_mode(512u, true, MongrelKvQuant::Int4Group32, 0u);
    }

    // 9d. Non-finite / invalid-quant rejection parity & hybrid F16/Q8_0 Bf16Direct parity.
    {
        for (uint16_t bad_bf : {uint16_t(0x7F80u), uint16_t(0xFF80u), uint16_t(0x7FC0u), uint16_t(0x7F81u)}) {
            std::vector<uint8_t> raw(64u, 0u);
            raw[34] = static_cast<uint8_t>(bad_bf & 0xFFu); raw[35] = static_cast<uint8_t>((bad_bf >> 8u) & 0xFFu);
            uint16_t dst[32];
            CHECK(mk_fast::mkkv_validate_finite_tensor(raw.data(), raw.size(), nullptr, 0u, MK_MKKV_QUANT_BF16, false) == MK_ERR_NON_FINITE &&
                  mk_fast::mkkv_dequant_to_bf16(raw.data(), raw.size(), nullptr, 0u, MK_MKKV_QUANT_BF16, 32u, dst, false) == MK_ERR_NON_FINITE,
                  "BF16 must reject 0x%04x", bad_bf);
        }
        uint8_t q[32]{}; uint16_t dst[32];
        const uint8_t s_inf[2] = {0x00u, 0x7Cu}, s_neg[2] = {0x00u, 0xBCu}, s_zero[2] = {0x00u, 0x00u}, s_one[2] = {0x00u, 0x3Cu};
        CHECK(mk_fast::mkkv_dequant_to_bf16(q, 32u, s_inf, 2u, MK_MKKV_QUANT_INT8_G32, 32u, dst, false) == MK_ERR_NON_FINITE, "INT8 Inf scale");
        CHECK(mk_fast::mkkv_dequant_to_bf16(q, 32u, s_neg, 2u, MK_MKKV_QUANT_INT8_G32, 32u, dst, false) == MK_ERR_BAD_QUANT, "INT8 neg scale");
        q[7] = 1u;
        CHECK(mk_fast::mkkv_dequant_to_bf16(q, 32u, s_zero, 2u, MK_MKKV_QUANT_INT8_G32, 32u, dst, false) == MK_ERR_BAD_QUANT, "INT8 zero scale");
        q[7] = 0x80u;
        CHECK(mk_fast::mkkv_dequant_to_bf16(q, 32u, s_one, 2u, MK_MKKV_QUANT_INT8_G32, 32u, dst, false) == MK_ERR_BAD_QUANT, "INT8_MIN");
        for (uint32_t u : {0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFFFFFFFu, 0x7F7FFFFFu, 0xFF7FFFFFu}) {
            float f[16]{}; std::memcpy(&f[9], &u, sizeof(float));
            CHECK(mk_fast::f32_to_bf16_checked(f, 16u, dst) == MK_ERR_NON_FINITE, "f32_to_bf16 must reject 0x%08x", u);
        }
        ChspTargetContract cc{true, 256u, 1u, 1u, 32u, 4u, 2u, 8u, 8u, 2u, 64u, 0u, "MA"};
        ChspHydrationPlan src; src.n_pos = 4u; src.tmax = 256u;
        src.mamba_layers.push_back({0u, std::vector<float>(3u * 32u, 0.25f), std::vector<float>(2u * 8u * 8u, -0.25f)});
        ChspStagedAttnLayer al; al.k_f32.resize(4u * 2u * 64u); al.v_f32.resize(4u * 2u * 64u);
        for (size_t i = 0; i < al.k_f32.size(); ++i) {
            al.k_f32[i] = std::cos(static_cast<float>(i) * 0.07f) * 2.0f;
            al.v_f32[i] = std::sin(static_cast<float>(i) * 0.05f) * 2.0f;
        }
        src.attn_layers.push_back(std::move(al)); src.last_hidden.assign(64u, 0.1f);
        MongrelKvConfig cfg = MongrelKvConfig::disabled(); cfg.allow_inline_pages = true;
        for (uint8_t kvt : {uint8_t(0u), uint8_t(1u)}) {
            std::vector<uint8_t> wire;
            CHECK(encode_chsp_page(src, cc, 64u, 4u, 1u, 16u, kvt, 0u, wire).ok(), "encode CHSP kv_type=%u", kvt);
            MongrelKvLoadRequest lr; lr.has_inline_page = true; lr.inline_page_bytes = wire;
            MongrelKvVerifiedPage vp;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, vp).ok(), "verify CHSP kv_type=%u", kvt);
            ChspHydrationPlan ref_p, fast_p;
            CHECK(plan_chsp_hydration(vp, cc, ref_p, MongrelKvStageMode::FullHostF32AndBf16).ok() &&
                  plan_chsp_hydration(vp, cc, fast_p, MongrelKvStageMode::Bf16Direct).ok(), "plan CHSP kv_type=%u", kvt);
            CHECK(fast_p.attn_layers[0].k_f32.empty() && fast_p.attn_layers[0].v_f32.empty() &&
                  fast_p.attn_layers[0].k_bf16 == ref_p.attn_layers[0].k_bf16 &&
                  fast_p.attn_layers[0].v_bf16 == ref_p.attn_layers[0].v_bf16, "CHSP kv_type=%u parity", kvt);
        }
        uint8_t bad_f16[64]{}; bad_f16[11] = 0x7Eu;
        CHECK(mk_fast::hybrid_kv_dequant_to_bf16(bad_f16, sizeof(bad_f16), 0u, 1u, 1u, 32u, dst, false) == MK_ERR_NON_FINITE, "hybrid F16 NaN");
        uint8_t bad_q8[34]{}; bad_q8[1] = 0xFCu;
        CHECK(mk_fast::hybrid_kv_dequant_to_bf16(bad_q8, sizeof(bad_q8), 1u, 1u, 1u, 32u, dst, false) == MK_ERR_NON_FINITE, "hybrid Q8_0 -Inf");
    }

    // 9e. MongrelKvPageStore zero-copy shared_ptr lookup + preverified handle expected-digest fail-closed.
    {
        auto & opts = tqserve::serve_options();
        const auto saved_mk = opts.mongrel_kv;
        opts.mongrel_kv = MongrelKvConfig::disabled(); opts.mongrel_kv.allow_inline_pages = true;
        tqserve::mongrelkv_page_store().clear();
        MkkvExportLayer el{23u, true, 64u, MongrelKvQuant::Bf16, std::vector<float>(128u, 0.75f), std::vector<float>(128u, -0.25f)};
        std::vector<uint8_t> wire;
        CHECK(encode_mkkv_page(3u, false, MongrelKvQuant::Bf16, 2u, 1u, {el}, false, wire).ok(), "encode handle page");
        tqserve::MongrelKvPageStore::Entry entry;
        CHECK(tqserve::mongrelkv_page_store().register_page(opts.mongrel_kv, "mkkv", "t-fast", "h-fast", wire, entry).empty(), "register handle");
        const auto req_ok = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h-fast"})",
            32, "", true, false, "none", nullptr, nullptr, "t-fast");
        CHECK(req_ok.ok && req_ok.mongrel_kv && req_ok.mongrel_kv->page_bytes.empty() &&
              req_ok.mongrel_kv->shared_page_bytes != nullptr && req_ok.mongrel_kv->verify_pinned_integrity().ok(),
              "resident handle zero-copy & TOCTOU check failed");
        const auto req_bad_crc = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_handle":"h-fast","expected_crc32":1}})",
            32, "", true, false, "none", nullptr, nullptr, "t-fast");
        CHECK(!req_bad_crc.ok, "wrong expected_crc32 on preverified handle must fail closed");
        tqserve::mongrelkv_page_store().clear();
        opts.mongrel_kv = saved_mk;
    }

    // 9f. Independent-oracle damaged-page parse parity: mk_mkkv_parse vs mkkv_parse_and_validate.
    {
        auto check_parse_parity = [](const uint8_t * buf, size_t n, int strict_bolt, const char * tag) {
            mk_mkkv_page_t orig{};
            const mk_status_t st_orig = mk_mkkv_parse(buf, n, strict_bolt, &orig);
            mk_mkkv_page_free(&orig);
            mk_fast::MkkvParsedPage fast;
            const mk_status_t st_fast = mk_fast::mkkv_parse_and_validate(buf, n, strict_bolt, fast);
            CHECK((st_orig == MK_OK) == (st_fast == MK_OK),
                  "parse oracle mismatch (%s, n=%zu, strict=%d): orig=%d fast=%d",
                  tag, n, strict_bolt, static_cast<int>(st_orig), static_cast<int>(st_fast));
        };
        const std::pair<bool, MongrelKvQuant> specs[4] = {
            {false, MongrelKvQuant::Bf16}, {false, MongrelKvQuant::Int8Group32},
            {false, MongrelKvQuant::Int4Group32}, {true, MongrelKvQuant::Int4Group32}};
        const uint8_t probe_vals[7] = {0x00u, 0x01u, 0x7Cu, 0x7Eu, 0x7Fu, 0x80u, 0xFFu};
        for (const auto & [v2_mix, q] : specs) {
            const std::vector<uint8_t> base = build_mkkv(2u, 1u, 64u, v2_mix, q, true);
            const size_t L = base.size();
            check_parse_parity(base.data(), L, 0, "valid");
            check_parse_parity(base.data(), L, 1, "strict_bolt");
            mk_fast::MkkvParsedPage layout;
            CHECK(mk_fast::mkkv_parse_headers(base.data(), L, 0, layout) == MK_OK, "layout headers");
            for (size_t tlen = 0; tlen <= std::min<size_t>(L, 48u); ++tlen) check_parse_parity(base.data(), tlen, 0, "trunc_head");
            for (const auto & lv : layout.layers) {
                const size_t k_off = static_cast<size_t>(lv.k_data - base.data()), v_off = static_cast<size_t>(lv.v_data - base.data());
                for (size_t tlen : {k_off - 1u, k_off, v_off, v_off + lv.v_data_len}) check_parse_parity(base.data(), tlen, 0, "trunc_layer");
            }
            for (size_t tlen : {L / 2u, L - 2u, L - 1u}) check_parse_parity(base.data(), tlen, 0, "trunc_tail");
            std::vector<uint8_t> mut = base;
            const size_t desc_bytes = v2_mix ? MK_MKKV_V2_LAYER_DESC_BYTES : MK_MKKV_V1_LAYER_DESC_BYTES;
            auto should_mutate = [&](size_t off) -> bool {
                if (off < 20u || (off % 11u) == 0u || off + 4u >= L) return true;
                for (const auto & lv : layout.layers) {
                    const size_t k_off = static_cast<size_t>(lv.k_data - base.data());
                    if (off + desc_bytes >= k_off && off < k_off) return true;
                    if (lv.k_scales_f16 && off >= static_cast<size_t>(lv.k_scales_f16 - base.data()) &&
                        off < static_cast<size_t>(lv.k_scales_f16 - base.data()) + lv.k_scales_len) return true;
                    if (lv.v_scales_f16 && off >= static_cast<size_t>(lv.v_scales_f16 - base.data()) &&
                        off < static_cast<size_t>(lv.v_scales_f16 - base.data()) + lv.v_scales_len) return true;
                }
                return false;
            };
            for (size_t off = 0; off < L; ++off) {
                if (!should_mutate(off)) continue;
                const uint8_t orig_b = base[off];
                for (uint8_t val : {static_cast<uint8_t>(orig_b ^ 0x01u), static_cast<uint8_t>(orig_b ^ 0x80u)}) {
                    mut[off] = val; check_parse_parity(mut.data(), L, 0, "mut_xor");
                }
                for (uint8_t val : probe_vals) {
                    if (val == orig_b) continue;
                    mut[off] = val; check_parse_parity(mut.data(), L, 0, "mut_val");
                    if (off < 20u) check_parse_parity(mut.data(), L, 1, "mut_hdr_strict");
                }
                mut[off] = orig_b;
            }
            for (size_t extra : {size_t(1u), size_t(4u), size_t(64u)}) {
                std::vector<uint8_t> padded = base; padded.insert(padded.end(), extra, 0xA5u);
                check_parse_parity(padded.data(), padded.size(), 0, "trailing");
                padded[L - 1u] = 0xFFu; check_parse_parity(padded.data(), padded.size(), 0, "dual_fault");
            }
        }
        // >2 MiB mixed-v2 damaged page exercising parallel mkkv_parse_and_validate & parallel Bf16Direct error return.
        const std::vector<uint8_t> big = build_mkkv(512u, 2u, 256u, true, MongrelKvQuant::Int4Group32, true);
        CHECK(big.size() >= (2u << 20), "expected >2 MiB mixed-v2 page");
        check_parse_parity(big.data(), big.size(), 0, "big_valid");
        check_parse_parity(big.data(), big.size() - 1u, 0, "big_trunc");
        std::vector<uint8_t> big_mut = big;
        big_mut.push_back(0u); check_parse_parity(big_mut.data(), big_mut.size(), 0, "big_trailing"); big_mut.pop_back();
        big_mut[big_mut.size() - 1u] = 0x7Eu; check_parse_parity(big_mut.data(), big_mut.size(), 0, "big_last_scale_nan");
        MkkvTargetContract bc; bc.context_length = 4096u;
        for (uint16_t lid : kGlayers) bc.layers.push_back({lid, true, true, 2u, 256u, MongrelKvRopeStyle::Gemma4Proportional, 64u, 1000000.0, 1.0, false, 0.0, {}});
        MongrelKvVerifiedPage bad_vp; bad_vp.format = MongrelKvFormat::Mkkv; bad_vp.page_bytes = big_mut;
        bad_vp.pinned_crc32 = mk_fast::crc32(big_mut.data(), big_mut.size()); bad_vp.pinned_sha256 = mk_fast::sha256_hex(big_mut.data(), big_mut.size());
        MkkvHydrationPlan bad_plan;
        CHECK(!plan_mkkv_hydration(bad_vp, bc, bad_plan, MongrelKvStageMode::Bf16Direct).ok(), "parallel Bf16Direct must fail on NaN scale");
        big_mut[big_mut.size() - 1u] = big.back(); big_mut[big_mut.size() - 64u] = 0x80u;
        check_parse_parity(big_mut.data(), big_mut.size(), 0, "big_last_payload");
    }

    // 9g. Empty 0-byte .raw sidecar parity: canonical loader and fast streaming loader both report has_raw == false.
    if (mk_has_confined_posix_loader()) {
        const std::vector<uint8_t> wire = build_mkkv(2u, 1u, 64u, false, MongrelKvQuant::Bf16, false);
        const fs::path tmp = fs::temp_directory_path() / "tqllm_mk_empty_raw_sidecar_test";
        const std::string tmp_dir = tmp.string();
        std::error_code ec; fs::remove_all(tmp, ec); fs::create_directories(tmp, ec);
        CHECK(tqserve::mongrelkv_write_confined_page(tmp_dir, "page.mkkv", wire).empty(), "write page.mkkv");
        { std::ofstream empty_raw(tmp / "page.raw", std::ios::binary | std::ios::trunc); CHECK(empty_raw.good(), "0-byte .raw"); }
        mk_confined_bundle_t canon{};
        CHECK(mk_read_confined_bundle(tmp_dir.c_str(), "page.mkkv", MK_MAX_PAGE_BYTES, &canon) == MK_OK, "canonical bundle read");
        const bool canon_has_raw = (canon.has_raw && canon.raw_bytes && canon.raw_len > 0u);
        mk_confined_bundle_free(&canon);
        std::vector<uint8_t> f_page, f_man, f_raw; uint32_t f_crc = 0u; uint8_t f_sha[MK_SHA256_BYTES]{};
        bool f_has_man = true, f_has_raw = true;
        CHECK(mk_fast::read_confined_bundle_streaming(
                  tmp_dir.c_str(), "page.mkkv", MK_MAX_PAGE_BYTES,
                  f_page, f_crc, f_sha, f_has_man, f_man, f_has_raw, f_raw) == MK_OK &&
              !canon_has_raw && !f_has_raw && f_raw.empty() && !f_has_man && f_man.empty() &&
              f_page == wire && f_crc == mk_crc32(wire.data(), wire.size()),
              "0-byte .raw sidecar must report has_raw == false");
        MongrelKvConfig cfg = MongrelKvConfig::disabled(); cfg.allowed_page_dirs.push_back(tmp_dir);
        MongrelKvLoadRequest lr; lr.page_path = "page.mkkv"; MongrelKvVerifiedPage vp;
        CHECK(load_and_verify_mongrel_kv(cfg, lr, vp).ok() && vp.n_tokens == 2u, "load_and_verify with 0-byte .raw");
        fs::remove_all(tmp, ec);
    }
}

}  // namespace

int main() {
    // Always run self-contained unit & review regression tests (zero external fixture dependency).
    test_pr_review_regressions();
    test_fast_load_parity_and_rejection();

    const fs::path cdir = find_conformance_dir();
    if (!cdir.empty() && fs::exists(cdir / "vectors.json")) {
        const Json vectors = parse_json(read_text(cdir / "vectors.json"));

        test_positive_conformance(cdir, vectors);
        test_negative_conformance(cdir, vectors);
        test_rope_conformance(cdir, vectors);
        test_security_and_confinement(cdir, vectors);
        test_speculative_rollback_preserves_injected_kv_pages(cdir);
        test_serving_api_and_cache_isolation(cdir, vectors);
        test_hybrid_audit_fixes_and_page_store(cdir);
    } else {
        std::printf("NOTE: external MongrelKV conformance vectors not found; skipped vector suite "
                    "(set MONGRELKV_CONFORMANCE_DIR or configure with -DTQLLM_FETCH_MONGRELKV_CONFORMANCE=ON)\n");
    }

    if (g_failures == 0) {
        std::printf("ALL TQLLM MONGRELKV TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "TQLLM MONGRELKV TESTS FAILED: %d failure(s)\n", g_failures);
    return 1;
}
