// Fast-load parity of test-mongrelkv: CRC32, SHA-256, direct-to-BF16, chunked RoPE, hybrid pages, rejection.

#include "mongrelkv_test.hpp"
#include "mongrelkv.hpp"
#include "mongrelkv_fast.hpp"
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

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace tqllm;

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

void test_mongrelkv_cap_overrides() {
    struct ScopedEnvVar {
        std::string name;
        bool had_old = false;
        std::string old_val;
        explicit ScopedEnvVar(const char * n) : name(n) {
            if (const char * v = std::getenv(n)) {
                had_old = true;
                old_val = v;
            }
        }
        void set(const char * v) const {
#if defined(_WIN32)
            const int rc = _putenv_s(name.c_str(), v ? v : "");
            CHECK(rc == 0, "_putenv_s(%s) failed: %d", name.c_str(), rc);
#else
            const int rc = v ? ::setenv(name.c_str(), v, 1) : ::unsetenv(name.c_str());
            CHECK(rc == 0, "setenv/unsetenv(%s) failed", name.c_str());
#endif
        }
        ~ScopedEnvVar() {
#if defined(_WIN32)
            (void) _putenv_s(name.c_str(), had_old ? old_val.c_str() : "");
#else
            if (had_old) (void) ::setenv(name.c_str(), old_val.c_str(), 1);
            else (void) ::unsetenv(name.c_str());
#endif
        }
    };

    auto parse_hint_min = [](const std::string & msg, const std::string & needle) -> uint64_t {
        const size_t pos = msg.find(needle);
        if (pos == std::string::npos) return 0u;
        const size_t beg = pos + needle.size();
        size_t end = beg;
        while (end < msg.size() && msg[end] >= '0' && msg[end] <= '9') ++end;
        return (end > beg) ? std::stoull(msg.substr(beg, end - beg)) : 0u;
    };
    auto write_u16_le = [](uint8_t * p, uint16_t v) {
        p[0] = static_cast<uint8_t>(v & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    };
    auto write_u32_le = [](uint8_t * p, uint32_t v) {
        p[0] = static_cast<uint8_t>(v & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };

    // 1. Strict production decimal parsers (C++, C, and CLI) - ALL platforms including 32-bit & Windows.
    {
        size_t out = 0u, cout = 0u;
        bool from_env = true;
        CHECK(parse_mongrelkv_byte_limit(nullptr, "TEST", 1024u, 4096u, out, &from_env).ok() &&
                  out == 1024u && !from_env,
              "unset byte limit must return default with from_env=false");
        CHECK(parse_mongrelkv_byte_limit("1", "TEST", 1024u, 4096u, out, &from_env).ok() &&
                  out == 1u && from_env &&
                  mk_parse_positive_size_limit("1", 4096u, &cout) == MK_OK && cout == 1u,
              "byte limit '1' must succeed in C++ and C parsers");
        CHECK(parse_mongrelkv_byte_limit("4096", "TEST", 1024u, 4096u, out, &from_env).ok() &&
                  out == 4096u && from_env &&
                  mk_parse_positive_size_limit("4096", 4096u, &cout) == MK_OK && cout == 4096u,
              "byte limit at exact hard_max must succeed in C++ and C parsers");
        for (const char * bad : {"", "0", "000", "-1", "+1024", " 1024", "1024 ", "\t512", "512\n",
                                 "abc", "1024M", "4G", "1.5", "0x100", "4097",
                                 "99999999999999999999999999999999"}) {
            CHECK(!parse_mongrelkv_byte_limit(bad, "TEST", 1024u, 4096u, out).ok() &&
                      mk_parse_positive_size_limit(bad, 4096u, &cout) != MK_OK,
                  "both C++ and C strict parsers must reject '%s'", bad);
        }
        CHECK(!parse_mongrelkv_byte_limit("9", "TEST", 1u, 5u, out).ok() &&
                  mk_parse_positive_size_limit("9", 5u, &cout) == MK_ERR_SIZE_LIMIT,
              "single digit > hard_max must fail closed without underflow");

        MongrelKvConfig cli_cfg;
        tqserve::parse_mongrelkv_max_page_bytes_cli(std::to_string(kMongrelKvMaxPageBytes), cli_cfg);
        CHECK(cli_cfg.max_page_bytes == kMongrelKvMaxPageBytes && cli_cfg.has_explicit_max_page_bytes,
              "CLI parser must set has_explicit_max_page_bytes even when value equals compiled default");
        const std::string over_cli = std::to_string(static_cast<uint64_t>(kMongrelKvHardMaxPageBytes) + 1ULL);
        for (const char * bad : {"", "0", "-1", "+1024", " 1024", "1024x", "1G",
                                 "18446744073709551616", over_cli.c_str()}) {
            bool threw = false;
            try { tqserve::parse_mongrelkv_max_page_bytes_cli(bad, cli_cfg); } catch (const std::invalid_argument &) { threw = true; }
            CHECK(threw, "CLI --mongrel-kv-max-page-bytes must reject '%s'", bad);
        }
    }

    // 2. Explicit-vs-env precedence (below, equal-to-default, above-default) & malformed env fail-closed.
    {
        ScopedEnvVar env_blob("MONGRELKV_MAX_BLOB_BYTES");
        ScopedEnvVar env_dec("MONGRELKV_MAX_DECODED_BYTES");
        env_blob.set("65536");
        env_dec.set("131072");

        MongrelKvResolvedLimits lims{};
        CHECK(mongrelkv_resolve_effective_limits(MongrelKvConfig{}, lims).ok() &&
                  lims.disk_bytes == 65536u && lims.disk_source == MongrelKvLimitSource::Env &&
                  lims.inline_bytes == 65536u && lims.inline_source == MongrelKvLimitSource::Env &&
                  lims.decoded_bytes == 131072u && lims.decoded_source == MongrelKvLimitSource::Env,
              "default config must resolve from valid env vars with Env attribution");

        MongrelKvConfig eq_cfg;
        eq_cfg.has_explicit_max_page_bytes = true;
        eq_cfg.has_explicit_max_inline_bytes = true;
        eq_cfg.has_explicit_max_decoded_bytes = true;
        CHECK(mongrelkv_resolve_effective_limits(eq_cfg, lims).ok() &&
                  lims.disk_bytes == kMongrelKvMaxPageBytes && lims.disk_source == MongrelKvLimitSource::ConfigDisk &&
                  lims.inline_bytes == kMongrelKvDefaultInlineBytes && lims.inline_source == MongrelKvLimitSource::ConfigInline &&
                  lims.decoded_bytes == kMongrelKvDefaultDecodedBytes && lims.decoded_source == MongrelKvLimitSource::ConfigDecoded,
              "explicit config equal to compiled defaults must override env vars");

        MongrelKvConfig lo_cfg;
        lo_cfg.max_page_bytes = 32768u;
        lo_cfg.max_inline_bytes = 16384u;
        lo_cfg.max_decoded_bytes = 65536u;
        CHECK(mongrelkv_resolve_effective_limits(lo_cfg, lims).ok() &&
                  lims.disk_bytes == 32768u && lims.disk_source == MongrelKvLimitSource::ConfigDisk &&
                  lims.inline_bytes == 16384u && lims.inline_source == MongrelKvLimitSource::ConfigInline &&
                  lims.decoded_bytes == 65536u && lims.decoded_source == MongrelKvLimitSource::ConfigDecoded,
              "explicit config below defaults must override env vars");

        if constexpr (kMongrelKvHardMaxPageBytes > kMongrelKvMaxPageBytes &&
                      kMongrelKvHardMaxDecodedBytes > kMongrelKvDefaultDecodedBytes) {
            MongrelKvConfig hi_cfg;
            hi_cfg.max_page_bytes = kMongrelKvHardMaxPageBytes;
            hi_cfg.max_inline_bytes = kMongrelKvHardMaxPageBytes;
            hi_cfg.max_decoded_bytes = kMongrelKvHardMaxDecodedBytes;
            CHECK(mongrelkv_resolve_effective_limits(hi_cfg, lims).ok() &&
                      lims.disk_bytes == kMongrelKvHardMaxPageBytes && lims.disk_source == MongrelKvLimitSource::ConfigDisk &&
                      lims.inline_bytes == kMongrelKvHardMaxPageBytes && lims.inline_source == MongrelKvLimitSource::ConfigInline &&
                      lims.decoded_bytes == kMongrelKvHardMaxDecodedBytes && lims.decoded_source == MongrelKvLimitSource::ConfigDecoded,
                  "explicit config above defaults must override env vars");
        }

        const std::string over_blob = std::to_string(static_cast<uint64_t>(kMongrelKvHardMaxPageBytes) + 1ULL);
        const std::string over_dec = std::to_string(static_cast<uint64_t>(kMongrelKvHardMaxDecodedBytes) + 1ULL);
        for (const char * bad : {"0", "-1", "+4096", " 4096", "4096 ", "abc", "4G",
                                 "999999999999999999999999999999", over_blob.c_str()}) {
            env_blob.set(bad);
            size_t r = 0u;
            CHECK(!mongrelkv_resolve_max_blob_bytes(r).ok() &&
                      !mongrelkv_resolve_effective_limits(eq_cfg, lims).ok() &&
                      !mongrelkv_resolve_effective_limits(lo_cfg, lims).ok(),
                  "malformed MONGRELKV_MAX_BLOB_BYTES='%s' must fail closed even with explicit config", bad);
        }
#if !defined(_WIN32)
        env_blob.set("");
        CHECK(!mongrelkv_resolve_effective_limits(eq_cfg, lims).ok(),
              "empty MONGRELKV_MAX_BLOB_BYTES must fail closed on POSIX");
#endif
        env_blob.set(nullptr);
        for (const char * bad : {"0", "-1", "+4096", " 4096", "4096 ", "abc", "16G",
                                 "999999999999999999999999999999", over_dec.c_str()}) {
            env_dec.set(bad);
            size_t r = 0u;
            CHECK(!mongrelkv_resolve_max_decoded_bytes(r).ok() &&
                      !mongrelkv_resolve_effective_limits(eq_cfg, lims).ok() &&
                      !mongrelkv_resolve_effective_limits(lo_cfg, lims).ok(),
                  "malformed MONGRELKV_MAX_DECODED_BYTES='%s' must fail closed even with explicit config", bad);
        }
#if !defined(_WIN32)
        env_dec.set("");
        CHECK(!mongrelkv_resolve_effective_limits(eq_cfg, lims).ok(),
              "empty MONGRELKV_MAX_DECODED_BYTES must fail closed on POSIX");
#endif
        env_dec.set(nullptr);
        CHECK(!eq_cfg.validate_startup_policy().ok(),
              "explicit --mongrel-kv-max-page-bytes equal to default must require enabling MongrelKV");
        CHECK(MongrelKvConfig::disabled().validate_startup_policy().ok(),
              "disabled config validate_startup_policy must remain unaffected");
    }

    // 3. encode_mkkv_page v1 & v2 exact wire & decoded diagnostics + allocation-independent hard-max sizing.
    {
        ScopedEnvVar env_blob("MONGRELKV_MAX_BLOB_BYTES");
        ScopedEnvVar env_dec("MONGRELKV_MAX_DECODED_BYTES");
        env_blob.set(nullptr);
        env_dec.set(nullptr);

        std::vector<MkkvExportLayer> exp_layers(2);
        for (size_t li = 0; li < 2u; ++li) {
            exp_layers[li].layer_id = static_cast<uint16_t>(li == 0u ? 5u : 11u);
            exp_layers[li].is_global = true;
            exp_layers[li].head_dim = 64u;
            exp_layers[li].quant = (li == 0u) ? MongrelKvQuant::Int4Group32 : MongrelKvQuant::Int8Group32;
            exp_layers[li].k_f32.assign(16u * 2u * 64u, 0.25f);
            exp_layers[li].v_f32.assign(16u * 2u * 64u, -0.25f);
        }
        for (bool v2 : {false, true}) {
            std::vector<uint8_t> enc_out;
            env_blob.set("64");
            const auto ew = encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                             MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false, enc_out);
            const uint64_t wire_req = parse_hint_min(ew.message, "set MONGRELKV_MAX_BLOB_BYTES to at least ");
            CHECK(!ew.ok() && wire_req > 64u, "encode_mkkv_page(v2=%d) wire hint missing: %s", int(v2), ew.message.c_str());
            env_blob.set(std::to_string(wire_req - 1u).c_str());
            CHECK(!encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                    MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false, enc_out).ok(),
                  "encode_mkkv_page wire_req - 1 must fail");
            env_blob.set(std::to_string(wire_req).c_str());
            CHECK(encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                   MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false, enc_out).ok() &&
                      enc_out.size() == wire_req,
                  "encode_mkkv_page(v2=%d) exact wire hint must succeed", int(v2));
            env_blob.set(nullptr);

            env_dec.set("1024");
            const auto ed = encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                             MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false, enc_out);
            const uint64_t dec_req = parse_hint_min(ed.message, "set MONGRELKV_MAX_DECODED_BYTES to at least ");
            CHECK(!ed.ok() && dec_req == 2u * 16u * 2u * 64u * 8u,
                  "encode_mkkv_page(v2=%d) decoded hint mismatch: %s", int(v2), ed.message.c_str());
            env_dec.set(std::to_string(dec_req).c_str());
            CHECK(encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                   MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false, enc_out).ok(),
                  "encode_mkkv_page(v2=%d) exact decoded hint must succeed", int(v2));
            env_dec.set(nullptr);

            // 3b. Explicit MongrelKvConfig precedence on export (both lower and higher than env/default,
            //     for both disk and inline targets) + mk_mkkv_encode_v{1,2}_bounded parity.
            MongrelKvConfig lo_disk = MongrelKvConfig::disabled();
            lo_disk.max_page_bytes = static_cast<size_t>(wire_req - 1u);
            lo_disk.has_explicit_max_page_bytes = true;
            env_blob.set(std::to_string(wire_req * 4u).c_str());
            const auto e_lo_disk = encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                                    MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false,
                                                    enc_out, &lo_disk, /*inline_target=*/false);
            CHECK(!e_lo_disk.ok() &&
                      parse_hint_min(e_lo_disk.message, "set --mongrel-kv-max-page-bytes to at least ") == wire_req,
                  "explicit CLI disk cap lower than env must reject encode_mkkv_page(v2=%d): %s",
                  int(v2), e_lo_disk.message.c_str());

            MongrelKvConfig hi_disk = MongrelKvConfig::disabled();
            hi_disk.max_page_bytes = static_cast<size_t>(wire_req);
            hi_disk.has_explicit_max_page_bytes = true;
            env_blob.set("64");
            CHECK(encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                   MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false,
                                   enc_out, &hi_disk, /*inline_target=*/false).ok() &&
                      enc_out.size() == wire_req,
                  "explicit CLI disk cap higher than tight env must succeed in encode_mkkv_page(v2=%d)", int(v2));

            MongrelKvConfig hi_inline = MongrelKvConfig::disabled();
            hi_inline.max_page_bytes = 64u;
            hi_inline.has_explicit_max_page_bytes = true;
            hi_inline.max_inline_bytes = static_cast<size_t>(wire_req);
            hi_inline.has_explicit_max_inline_bytes = true;
            CHECK(encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                   MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false,
                                   enc_out, &hi_inline, /*inline_target=*/true).ok() &&
                      enc_out.size() == wire_req,
                  "inline export target must honor explicit max_inline_bytes above tight env/disk cap (v2=%d)", int(v2));
            hi_inline.max_inline_bytes = static_cast<size_t>(wire_req - 1u);
            const auto e_lo_inl = encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                                   MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false,
                                                   enc_out, &hi_inline, /*inline_target=*/true);
            CHECK(!e_lo_inl.ok() &&
                      parse_hint_min(e_lo_inl.message, "set max_inline_bytes to at least ") == wire_req,
                  "inline export target lower than env must print max_inline_bytes hint (v2=%d): %s",
                  int(v2), e_lo_inl.message.c_str());

            MongrelKvConfig dec_cfg = MongrelKvConfig::disabled();
            dec_cfg.max_decoded_bytes = static_cast<size_t>(dec_req);
            dec_cfg.has_explicit_max_decoded_bytes = true;
            env_blob.set(nullptr);
            env_dec.set("1024");
            CHECK(encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                   MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false,
                                   enc_out, &dec_cfg, /*inline_target=*/false).ok(),
                  "explicit max_decoded_bytes higher than tight env must succeed in encode_mkkv_page(v2=%d)", int(v2));
            dec_cfg.max_decoded_bytes = static_cast<size_t>(dec_req - 1u);
            const auto e_lo_dec = encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                                   MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false,
                                                   enc_out, &dec_cfg, /*inline_target=*/false);
            CHECK(!e_lo_dec.ok() &&
                      parse_hint_min(e_lo_dec.message, "set max_decoded_bytes to at least ") == dec_req,
                  "explicit max_decoded_bytes lower than env must print max_decoded_bytes hint (v2=%d): %s",
                  int(v2), e_lo_dec.message.c_str());
            env_dec.set("bad");
            CHECK(!encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), v2,
                                    MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false,
                                    enc_out, &hi_disk, /*inline_target=*/false).ok(),
                  "malformed env must still fail closed with explicit export config (v2=%d)", int(v2));
            env_dec.set(nullptr);
            env_blob.set(nullptr);

            // Direct C API tests for mk_mkkv_encode_v1_bounded / mk_mkkv_encode_v2_bounded.
            mk_mkkv_layer_input_t c_in[2]{};
            for (size_t li = 0u; li < 2u; ++li) {
                c_in[li].layer_id = exp_layers[li].layer_id;
                c_in[li].is_global = 1u;
                c_in[li].head_dim = static_cast<uint16_t>(exp_layers[li].head_dim);
                c_in[li].quant = v2 ? (li == 0u ? MK_MKKV_QUANT_INT4_G32 : MK_MKKV_QUANT_INT8_G32)
                                    : MK_MKKV_QUANT_INT4_G32;
                c_in[li].k_f32 = exp_layers[li].k_f32.data();
                c_in[li].v_f32 = exp_layers[li].v_f32.data();
            }
            auto call_c_enc = [&](size_t max_p, size_t max_d, uint8_t ** out_p, size_t * out_n) -> mk_status_t {
                return v2 ? mk_mkkv_encode_v2_bounded(MK_SCOPE_GENERIC_GLOBAL, 16u, 2u, c_in, 2u, 0,
                                                      max_p, max_d, out_p, out_n)
                          : mk_mkkv_encode_v1_bounded(MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_INT4_G32,
                                                      16u, 2u, c_in, 2u, 0, max_p, max_d, out_p, out_n);
            };
            uint8_t * raw_c = nullptr;
            size_t len_c = 0u;
            env_blob.set("64");
            env_dec.set("1024");
            CHECK(call_c_enc(static_cast<size_t>(wire_req), static_cast<size_t>(dec_req), &raw_c, &len_c) == MK_OK &&
                      raw_c != nullptr && len_c == wire_req,
                  "direct mk_mkkv_encode_v%d_bounded must honor exact explicit limits over tight env", v2 ? 2 : 1);
            mk_free(raw_c);
            raw_c = nullptr;
            env_blob.set(nullptr);
            env_dec.set(nullptr);
            CHECK(call_c_enc(static_cast<size_t>(wire_req - 1u), static_cast<size_t>(dec_req), &raw_c, &len_c) ==
                          MK_ERR_SIZE_LIMIT &&
                      raw_c == nullptr,
                  "direct mk_mkkv_encode_v%d_bounded must reject explicit wire cap - 1", v2 ? 2 : 1);
            CHECK(call_c_enc(static_cast<size_t>(wire_req), static_cast<size_t>(dec_req - 1u), &raw_c, &len_c) ==
                          MK_ERR_SIZE_LIMIT &&
                      raw_c == nullptr,
                  "direct mk_mkkv_encode_v%d_bounded must reject explicit decoded cap - 1", v2 ? 2 : 1);
            CHECK(call_c_enc(MK_HARD_MAX_PAGE_BYTES + 1u, static_cast<size_t>(dec_req), &raw_c, &len_c) ==
                          MK_ERR_SIZE_LIMIT &&
                      raw_c == nullptr,
                  "direct mk_mkkv_encode_v%d_bounded must reject wire cap > hard max", v2 ? 2 : 1);
            CHECK(call_c_enc(static_cast<size_t>(wire_req), MK_HARD_MAX_DECODED_BYTES + 1u, &raw_c, &len_c) ==
                          MK_ERR_SIZE_LIMIT &&
                      raw_c == nullptr,
                  "direct mk_mkkv_encode_v%d_bounded must reject decoded cap > hard max", v2 ? 2 : 1);
            env_blob.set("bad");
            CHECK(call_c_enc(static_cast<size_t>(wire_req), static_cast<size_t>(dec_req), &raw_c, &len_c) != MK_OK &&
                      raw_c == nullptr,
                  "direct mk_mkkv_encode_v%d_bounded must fail closed on malformed blob env", v2 ? 2 : 1);
            env_blob.set(nullptr);
            env_dec.set("bad");
            CHECK(call_c_enc(static_cast<size_t>(wire_req), static_cast<size_t>(dec_req), &raw_c, &len_c) != MK_OK &&
                      raw_c == nullptr,
                  "direct mk_mkkv_encode_v%d_bounded must fail closed on malformed decoded env", v2 ? 2 : 1);
            env_dec.set(nullptr);
        }

        // Export request parsing + confined disk write cap enforcement (lower & higher than env).
        {
            std::vector<uint8_t> enc_wire;
            CHECK(encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), true,
                                   MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false, enc_wire).ok(),
                  "encode baseline export wire");
            struct DummyTok {
                std::vector<uint32_t> encode(const std::string &) const { return {1u, 2u}; }
                bool add_bos() const { return false; }
                uint32_t bos_id() const { return ~0u; }
            } dtok;
            auto no_render = [](const Json &, std::string &) { return std::vector<uint32_t>{}; };

            const std::string dir_tag =
#if !defined(_WIN32)
                std::to_string(static_cast<long long>(::getpid()));
#else
                "win";
#endif
            const fs::path exp_dir = fs::temp_directory_path() / ("tqllm_mk_export_cap_" + dir_tag);
            std::error_code ec;
            fs::remove_all(exp_dir, ec);
            fs::create_directories(exp_dir, ec);

            MongrelKvConfig ecfg = MongrelKvConfig::disabled();
            ecfg.allowed_page_dirs.push_back(exp_dir.string());
            ecfg.allow_export = true;
            ecfg.allow_inline_pages = true;
            ecfg.max_page_bytes = enc_wire.size() - 1u;
            ecfg.has_explicit_max_page_bytes = true;
            ecfg.max_inline_bytes = enc_wire.size() + 64u;
            ecfg.has_explicit_max_inline_bytes = true;
            env_blob.set(std::to_string(enc_wire.size() * 4u).c_str());

            tqserve::MongrelKvExportSpec dspec{};
            const std::string perr_d = tqserve::mongrelkv_parse_export_request(
                R"({"prompt_ids":[1,2],"output_path":"capped.mkkv"})", ecfg, "", dtok, no_render, dspec);
            CHECK(perr_d.empty() && dspec.opts.limits.has_value() && !dspec.opts.inline_target &&
                      dspec.opts.limits->disk_bytes == enc_wire.size() - 1u &&
                      dspec.opts.limits->disk_source == MongrelKvLimitSource::ConfigDisk,
                  "disk export request must capture explicit disk cap: %s", perr_d.c_str());

            const std::string wfail = tqserve::mongrelkv_write_confined_page(
                exp_dir.string(), dspec.output_path, enc_wire, nullptr,
                dspec.opts.limits->disk_bytes, dspec.opts.limits->disk_source);
            CHECK(!wfail.empty() &&
                      parse_hint_min(wfail, "set --mongrel-kv-max-page-bytes to at least ") == enc_wire.size() &&
                      !fs::exists(exp_dir / "capped.mkkv"),
                  "mongrelkv_write_confined_page must reject wire above CLI disk cap without writing file: %s",
                  wfail.c_str());

            // Explicit CLI disk cap higher than tight env must allow write.
            ecfg.max_page_bytes = enc_wire.size();
            env_blob.set("64");
            const std::string perr_hi = tqserve::mongrelkv_parse_export_request(
                R"({"prompt_ids":[1,2],"output_path":"capped.mkkv"})", ecfg, "", dtok, no_render, dspec);
            CHECK(perr_hi.empty() && dspec.opts.limits.has_value() && dspec.opts.limits->disk_bytes == enc_wire.size(),
                  "disk export parse with explicit cap > env must succeed: %s", perr_hi.c_str());
            const std::string wok = tqserve::mongrelkv_write_confined_page(
                exp_dir.string(), dspec.output_path, enc_wire, nullptr,
                dspec.opts.limits->disk_bytes, dspec.opts.limits->disk_source);
            CHECK(wok.empty() && fs::exists(exp_dir / "capped.mkkv"),
                  "mongrelkv_write_confined_page must allow wire <= explicit CLI cap > env: %s", wok.c_str());

            // Handle export must bind inline target & inline cap independently of disk cap.
            tqserve::MongrelKvExportSpec hspec{};
            const std::string perr_h = tqserve::mongrelkv_parse_export_request(
                R"({"prompt_ids":[1,2],"handle":"h_exp"})", ecfg, "", dtok, no_render, hspec);
            CHECK(perr_h.empty() && hspec.opts.limits.has_value() && hspec.opts.inline_target &&
                      hspec.opts.limits->inline_bytes == enc_wire.size() + 64u &&
                      hspec.opts.limits->inline_source == MongrelKvLimitSource::ConfigInline,
                  "handle export request must capture explicit inline cap: %s", perr_h.c_str());

            env_blob.set(nullptr);
            fs::remove_all(exp_dir, ec);
        }

        // 3c. Truncated and trailing-bytes MKKV pages whose parsed layer headers already exceed
        //     max_decoded_bytes must return MK_ERR_SIZE_LIMIT (+ exact out_limit_info), not TRUNCATED/TRAILING.
        {
            std::vector<uint8_t> mkkv_wire;
            CHECK(encode_mkkv_page(static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), true,
                                   MongrelKvQuant::Int4Group32, 16u, 2u, exp_layers, false, mkkv_wire).ok(),
                  "encode 2-layer MKKV wire for truncated/trailing cap test");
            constexpr uint64_t kLayerDec = 16ULL * 2ULL * 64ULL * 8ULL;  // 16,384 B per layer
            constexpr uint64_t kFullDec = 2ULL * kLayerDec;              // 32,768 B full page

            // (a) Trailing bytes with over-cap decoded geometry -> MK_ERR_SIZE_LIMIT + full-page limit info.
            std::vector<uint8_t> trailing_wire = mkkv_wire;
            trailing_wire.push_back(0xAAu);
            mk_fast::MkkvParsedPage parsed;
            mk_fast::MongrelKvLimitInfo lim{};
            mk_mkkv_page_t c_page{};
            CHECK(mk_fast::mkkv_parse_headers(trailing_wire.data(), trailing_wire.size(), 0, parsed,
                                              0u, static_cast<size_t>(kFullDec - 1u), &lim) == MK_ERR_SIZE_LIMIT &&
                      lim.decoded_exceeded && lim.required_bytes == kFullDec && lim.limit_bytes == kFullDec - 1u,
                  "trailing-bytes over-cap MKKV must return MK_ERR_SIZE_LIMIT with full decoded info");
            CHECK(mk_mkkv_parse_bounded(trailing_wire.data(), trailing_wire.size(), 0,
                                        0u, static_cast<size_t>(kFullDec - 1u), &c_page) == MK_ERR_SIZE_LIMIT,
                  "canonical mk_mkkv_parse_bounded must return MK_ERR_SIZE_LIMIT on trailing over-cap MKKV");
            env_dec.set(std::to_string(kFullDec - 1u).c_str());
            CHECK(mk_mkkv_parse(trailing_wire.data(), trailing_wire.size(), 0, &c_page) == MK_ERR_SIZE_LIMIT,
                  "canonical mk_mkkv_parse (env) must return MK_ERR_SIZE_LIMIT on trailing over-cap MKKV");
            env_dec.set(nullptr);
            // Control: once within decoded cap, trailing bytes still returns MK_ERR_TRAILING_BYTES.
            CHECK(mk_fast::mkkv_parse_headers(trailing_wire.data(), trailing_wire.size(), 0, parsed,
                                              0u, static_cast<size_t>(kFullDec), &lim) == MK_ERR_TRAILING_BYTES &&
                      mk_mkkv_parse_bounded(trailing_wire.data(), trailing_wire.size(), 0,
                                            0u, static_cast<size_t>(kFullDec), &c_page) == MK_ERR_TRAILING_BYTES,
                  "under-cap trailing MKKV must still return MK_ERR_TRAILING_BYTES");

            // (b) Truncated inside final layer payload with over-cap decoded geometry -> MK_ERR_SIZE_LIMIT + full info.
            std::vector<uint8_t> trunc_last(mkkv_wire.begin(), mkkv_wire.end() - 1);
            CHECK(mk_fast::mkkv_parse_headers(trunc_last.data(), trunc_last.size(), 0, parsed,
                                              0u, static_cast<size_t>(kFullDec - 1u), &lim) == MK_ERR_SIZE_LIMIT &&
                      lim.decoded_exceeded && lim.required_bytes == kFullDec && lim.limit_bytes == kFullDec - 1u,
                  "truncated-final-layer over-cap MKKV must return MK_ERR_SIZE_LIMIT with full decoded info");
            CHECK(mk_mkkv_parse_bounded(trunc_last.data(), trunc_last.size(), 0,
                                        0u, static_cast<size_t>(kFullDec - 1u), &c_page) == MK_ERR_SIZE_LIMIT,
                  "canonical mk_mkkv_parse_bounded must return MK_ERR_SIZE_LIMIT on truncated over-cap MKKV");
            env_dec.set(std::to_string(kFullDec - 1u).c_str());
            CHECK(mk_mkkv_parse(trunc_last.data(), trunc_last.size(), 0, &c_page) == MK_ERR_SIZE_LIMIT,
                  "canonical mk_mkkv_parse (env) must return MK_ERR_SIZE_LIMIT on truncated over-cap MKKV");
            env_dec.set(nullptr);
            // Control: once within decoded cap, truncated payload still returns MK_ERR_TRUNCATED.
            CHECK(mk_fast::mkkv_parse_headers(trunc_last.data(), trunc_last.size(), 0, parsed,
                                              0u, static_cast<size_t>(kFullDec), &lim) == MK_ERR_TRUNCATED &&
                      mk_mkkv_parse_bounded(trunc_last.data(), trunc_last.size(), 0,
                                            0u, static_cast<size_t>(kFullDec), &c_page) == MK_ERR_TRUNCATED,
                  "under-cap truncated MKKV must still return MK_ERR_TRUNCATED");

            // (c) Truncated right after layer-0 descriptor (before payload & layer-1 descriptor) when
            //     layer 0 alone already exceeds max_decoded_bytes -> MK_ERR_SIZE_LIMIT + layer-0 cumulative info.
            const size_t l0_desc_end = MK_MKKV_HEADER_BYTES + MK_MKKV_V2_LAYER_DESC_BYTES;
            std::vector<uint8_t> trunc_l0(mkkv_wire.begin(), mkkv_wire.begin() + static_cast<std::ptrdiff_t>(l0_desc_end));
            CHECK(mk_fast::mkkv_parse_headers(trunc_l0.data(), trunc_l0.size(), 0, parsed,
                                              0u, static_cast<size_t>(kLayerDec - 1u), &lim) == MK_ERR_SIZE_LIMIT &&
                      lim.decoded_exceeded && lim.required_bytes == kLayerDec && lim.limit_bytes == kLayerDec - 1u,
                  "truncated-layer0 over-cap MKKV must return MK_ERR_SIZE_LIMIT with cumulative decoded info");
            CHECK(mk_mkkv_parse_bounded(trunc_l0.data(), trunc_l0.size(), 0,
                                        0u, static_cast<size_t>(kLayerDec - 1u), &c_page) == MK_ERR_SIZE_LIMIT,
                  "canonical mk_mkkv_parse_bounded must return MK_ERR_SIZE_LIMIT on truncated layer-0 over-cap MKKV");
            // Truncated mid-layer-1 descriptor after full layer 0 already exceeds max_decoded_bytes.
            const size_t l0_payload_end = l0_desc_end + 2u * (16u * 2u * 64u / 2u) + 2u * ((16u * 2u * 64u / 32u) * 2u);
            std::vector<uint8_t> trunc_l1_desc(mkkv_wire.begin(),
                                               mkkv_wire.begin() + static_cast<std::ptrdiff_t>(l0_payload_end + 4u));
            CHECK(mk_fast::mkkv_parse_headers(trunc_l1_desc.data(), trunc_l1_desc.size(), 0, parsed,
                                              0u, static_cast<size_t>(kLayerDec - 1u), &lim) == MK_ERR_SIZE_LIMIT &&
                      lim.decoded_exceeded && lim.required_bytes == kLayerDec &&
                      mk_mkkv_parse_bounded(trunc_l1_desc.data(), trunc_l1_desc.size(), 0,
                                            0u, static_cast<size_t>(kLayerDec - 1u), &c_page) == MK_ERR_SIZE_LIMIT,
                  "truncated mid-layer-1 descriptor with over-cap layer 0 must return MK_ERR_SIZE_LIMIT");
        }

        // Allocation-independent canonical sizing + hard-max diagnostic (runs on ALL platforms & 32-bit!).
        mk_mkkv_layer_input_t huge_layers[10]{};
        for (size_t i = 0; i < 10u; ++i) {
            huge_layers[i].layer_id = static_cast<uint16_t>(5u + 6u * i);
            huge_layers[i].is_global = 1u;
            huge_layers[i].head_dim = 512u;
            huge_layers[i].quant = (i == 9u) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32;
        }
        uint64_t huge_wire = 0u, huge_dec = 0u;
        CHECK(mk_mkkv_measure_encoded_sizes(MK_MKKV_VERSION_V2, MK_SCOPE_GENERIC_GLOBAL, MK_MKKV_QUANT_INT4_G32,
                                            131072u, 4u, huge_layers, 10u, 0, &huge_wire, &huge_dec) == MK_OK &&
                  huge_dec == 21474836480ULL,
              "allocation-independent Gemma-4-31B 128K sizing must compute exact 20 GiB decoded bytes");
        const auto hard_err = mk_fast::format_limit_error(
            "MKKV", {huge_dec, static_cast<uint64_t>(kMongrelKvDefaultDecodedBytes), true, false,
                     MongrelKvLimitSource::Default},
            MK_ERR_SIZE_LIMIT, "MKKV encode failed");
        CHECK(hard_err.message.find("exceeds hard maximum") != std::string::npos &&
                  hard_err.message.find("increasing the configurable limit cannot help") != std::string::npos,
              "hard-max exceedance must explain increasing limit cannot help: %s", hard_err.message.c_str());
    }

    // 4. 64-bit Gemma-4-31B 4,004-token (~95.8 MiB wire / 656,015,360 B decoded FP32) full integration
    //    plus 24K (3.75 GiB FP32) and 64K (10 GiB FP32) anonymous-mmap header verification.
    if constexpr (sizeof(size_t) > 4u) {
        const uint16_t g31b_layers[10] = {5u, 11u, 17u, 23u, 29u, 35u, 41u, 47u, 53u, 59u};
        auto g31b_wire_size = [](uint32_t n_tokens) -> size_t {
            const size_t n_el = static_cast<size_t>(n_tokens) * 4u * 512u;
            const size_t slen = (n_el / 32u) * 2u;
            const size_t l_int4 = MK_MKKV_V2_LAYER_DESC_BYTES + 2u * (n_el / 2u) + 2u * slen;
            const size_t l_int8 = MK_MKKV_V2_LAYER_DESC_BYTES + 2u * n_el + 2u * slen;
            return MK_MKKV_HEADER_BYTES + 9u * l_int4 + l_int8;
        };
        auto populate_g31b_headers = [&](uint8_t * buf, uint32_t n_tokens, bool fill_scales) {
            std::memcpy(buf, "MKKV", 4u);
            write_u16_le(buf + 4u, MK_MKKV_VERSION_V2);
            buf[6u] = static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL);
            buf[7u] = MK_MKKV_QUANT_MIXED_V2;
            write_u16_le(buf + 8u, 0u);
            write_u16_le(buf + 10u, 4u);
            write_u32_le(buf + 12u, n_tokens);
            write_u16_le(buf + 16u, 10u);
            write_u16_le(buf + 18u, 0u);
            size_t pos = MK_MKKV_HEADER_BYTES;
            const size_t n_el = static_cast<size_t>(n_tokens) * 4u * 512u;
            const size_t slen = (n_el / 32u) * 2u;
            for (size_t i = 0u; i < 10u; ++i) {
                const bool is_q8 = (i == 9u);
                const uint32_t dlen = static_cast<uint32_t>(is_q8 ? n_el : (n_el / 2u));
                uint8_t * d = buf + pos;
                write_u16_le(d + 0u, g31b_layers[i]);
                write_u16_le(d + 2u, 512u);
                d[4u] = is_q8 ? 2u : 3u;
                d[5u] = 32u;
                d[6u] = 0u;
                d[7u] = 0u;
                write_u32_le(d + 8u, dlen);
                write_u32_le(d + 12u, dlen);
                write_u32_le(d + 16u, static_cast<uint32_t>(slen));
                write_u32_le(d + 20u, static_cast<uint32_t>(slen));
                pos += MK_MKKV_V2_LAYER_DESC_BYTES + 2u * static_cast<size_t>(dlen);
                if (fill_scales) {
                    for (size_t s = 0u; s < 2u * slen; s += 2u) {
                        buf[pos + s + 0u] = 0x00u;
                        buf[pos + s + 1u] = 0x3Cu;
                    }
                }
                pos += 2u * slen;
            }
        };

        ScopedEnvVar env_blob("MONGRELKV_MAX_BLOB_BYTES");
        ScopedEnvVar env_dec("MONGRELKV_MAX_DECODED_BYTES");
        env_blob.set(nullptr);
        env_dec.set(nullptr);

        constexpr uint32_t kTok4k = 4004u;
        constexpr uint64_t kExpectedDecoded4k = 10ULL * kTok4k * 4ULL * 512ULL * 8ULL;  // 656,015,360
        const size_t wire_sz = g31b_wire_size(kTok4k);
        CHECK(wire_sz == 100452612u && kExpectedDecoded4k == 656015360ULL,
              "Gemma-4-31B 4004-tok wire/decoded size math mismatch");
        auto shared_wire = std::make_shared<std::vector<uint8_t>>(wire_sz, 0u);
        populate_g31b_headers(shared_wire->data(), kTok4k, /*fill_scales=*/true);

        MkkvTargetContract g31b_contract;
        g31b_contract.context_length = 8192u;
        for (uint32_t l = 0u; l < 60u; ++l) {
            const bool is_glob = ((l % 6u) == 5u);
            MkkvTargetLayerContract lc;
            lc.layer_id = static_cast<uint16_t>(l);
            lc.is_global = is_glob;
            lc.has_kv = true;
            lc.n_kv_heads = is_glob ? 4u : 16u;
            lc.head_dim = is_glob ? 512u : 256u;
            lc.rope_style = is_glob ? MongrelKvRopeStyle::Gemma4Proportional : MongrelKvRopeStyle::NeoX;
            lc.rope_dim = is_glob ? 128u : 256u;
            lc.rope_base = is_glob ? 1000000.0 : 10000.0;
            g31b_contract.layers.push_back(std::move(lc));
        }

        MongrelKvConfig cfg = MongrelKvConfig::disabled();
        cfg.allow_inline_pages = true;
        MongrelKvLoadRequest lr;
        lr.has_inline_page = true;
        lr.shared_inline_page_bytes = shared_wire;
        lr.tenant_id = "gemma4-31b-4k";

        MongrelKvHostCache host_cache;
        MongrelKvVerifiedPage vp_ok;
        CHECK(load_and_verify_mongrel_kv(cfg, lr, vp_ok, &host_cache).ok() && vp_ok.n_tokens == kTok4k,
              "Gemma-4-31B 4004-tok page must pass out of the box");
        MkkvHydrationPlan plan_ok;
        CHECK(plan_mkkv_hydration(vp_ok, g31b_contract, plan_ok, MongrelKvStageMode::Bf16Direct).ok() &&
                  plan_ok.layers.size() == 10u && plan_ok.skipped_swa_layers.size() == 50u,
              "Gemma-4-31B 4004-tok Bf16Direct hydration must pass out of the box");
        plan_ok = MkkvHydrationPlan{};

        mk_mkkv_page_t c_page{};
        CHECK(mk_mkkv_parse(shared_wire->data(), shared_wire->size(), 0, &c_page) == MK_OK &&
                  c_page.n_tokens == kTok4k && c_page.n_layers == 10u,
              "canonical mk_mkkv_parse must accept Gemma-4-31B 4004-tok page out of the box");
        mk_mkkv_page_free(&c_page);

        // Explicit 256 MiB config cap -> prints max_decoded_bytes hint (never partial 328007680),
        // bypasses stale host_cache, and retrying with exact printed max_decoded_bytes succeeds.
        MongrelKvConfig strict_cfg = cfg;
        strict_cfg.max_decoded_bytes = 256u * 1024u * 1024u;
        MongrelKvVerifiedPage vp_fail;
        const auto err_strict = load_and_verify_mongrel_kv(strict_cfg, lr, vp_fail, &host_cache);
        const uint64_t cfg_hint = parse_hint_min(err_strict.message, "set max_decoded_bytes to at least ");
        CHECK(!err_strict.ok() && err_strict.kind == MongrelKvErrorKind::Security &&
                  cfg_hint == kExpectedDecoded4k &&
                  err_strict.message.find("328007680") == std::string::npos,
              "explicit 256 MiB config cap must print max_decoded_bytes 656015360 hint, got: %s",
              err_strict.message.c_str());
        strict_cfg.max_decoded_bytes = static_cast<size_t>(cfg_hint - 1u);
        CHECK(!load_and_verify_mongrel_kv(strict_cfg, lr, vp_fail, &host_cache).ok(), "cfg_hint - 1 must fail");
        strict_cfg.max_decoded_bytes = static_cast<size_t>(cfg_hint);
        MongrelKvVerifiedPage vp_exact;
        CHECK(load_and_verify_mongrel_kv(strict_cfg, lr, vp_exact, &host_cache).ok() &&
                  plan_mkkv_hydration(vp_exact, g31b_contract, plan_ok, MongrelKvStageMode::Bf16Direct).ok(),
              "retrying with exact printed max_decoded_bytes must succeed");
        plan_ok = MkkvHydrationPlan{};

        // Env 256 MiB cap (default cfg) -> prints MONGRELKV_MAX_DECODED_BYTES hint -> retrying via env succeeds.
        env_dec.set("268435456");
        const auto err_env_low = load_and_verify_mongrel_kv(cfg, lr, vp_fail, &host_cache);
        const uint64_t env_hint = parse_hint_min(err_env_low.message, "set MONGRELKV_MAX_DECODED_BYTES to at least ");
        CHECK(!err_env_low.ok() && env_hint == kExpectedDecoded4k &&
                  mk_mkkv_parse(shared_wire->data(), shared_wire->size(), 0, &c_page) == MK_ERR_SIZE_LIMIT,
              "env 256 MiB cap must print exact MONGRELKV_MAX_DECODED_BYTES hint: %s", err_env_low.message.c_str());
        env_dec.set(std::to_string(env_hint).c_str());
        MongrelKvVerifiedPage vp_env_ok;
        CHECK(load_and_verify_mongrel_kv(cfg, lr, vp_env_ok, &host_cache).ok() &&
                  mk_mkkv_parse(shared_wire->data(), shared_wire->size(), 0, &c_page) == MK_OK,
              "retrying with exact printed MONGRELKV_MAX_DECODED_BYTES must succeed");
        mk_mkkv_page_free(&c_page);
        env_dec.set(nullptr);

#if !defined(_WIN32)
        // Anonymous-mmap header checks (touches header/descriptor pages only; skips gracefully under tight RLIMIT_AS).
        struct MmapGuard {
            void * ptr = MAP_FAILED;
            size_t len = 0u;
            ~MmapGuard() { if (ptr != MAP_FAILED && len > 0u) ::munmap(ptr, len); }
        };
        int mmap_flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
        mmap_flags |= MAP_NORESERVE;
#endif
        {
            constexpr uint32_t kTok24k = 24576u;
            const size_t sz24 = g31b_wire_size(kTok24k);
            errno = 0;
            MmapGuard mm{::mmap(nullptr, sz24, PROT_READ | PROT_WRITE, mmap_flags, -1, 0), sz24};
            if (mm.ptr != MAP_FAILED) {
                populate_g31b_headers(static_cast<uint8_t *>(mm.ptr), kTok24k, /*fill_scales=*/false);
                mk_fast::MkkvParsedPage parsed;
                mk_fast::MongrelKvLimitInfo lim{};
                CHECK(mk_fast::mkkv_parse_headers(static_cast<const uint8_t *>(mm.ptr), sz24, 0, parsed, 0u, 0u, &lim) == MK_OK &&
                          parsed.n_tokens == kTok24k && parsed.layers.size() == 10u,
                      "24K Gemma-4-31B (3.75 GiB FP32) must pass mkkv_parse_headers out of the box");
            } else {
                const int err_no = errno;
                CHECK(err_no == ENOMEM, "unexpected mmap failure for 24K Gemma-4-31B test (errno=%d)", err_no);
                std::fprintf(stderr, "NOTE: skipped 24K mmap test due to ENOMEM\n");
            }
        }
        {
            constexpr uint32_t kTok64k = 65536u;
            constexpr uint64_t kDec64k = 10ULL * kTok64k * 4ULL * 512ULL * 8ULL;  // 10,737,418,240
            const size_t sz64 = g31b_wire_size(kTok64k);
            errno = 0;
            MmapGuard mm{::mmap(nullptr, sz64, PROT_READ | PROT_WRITE, mmap_flags, -1, 0), sz64};
            if (mm.ptr != MAP_FAILED) {
                populate_g31b_headers(static_cast<uint8_t *>(mm.ptr), kTok64k, /*fill_scales=*/false);
                mk_fast::MkkvParsedPage parsed;
                mk_fast::MongrelKvLimitInfo lim{};
                const mk_status_t st_def = mk_fast::mkkv_parse_headers(static_cast<const uint8_t *>(mm.ptr), sz64, 0, parsed, 0u, 0u, &lim);
                const auto err_def = mk_fast::format_limit_error("MKKV", lim, st_def, "MKKV parse failed");
                const uint64_t hint64 = parse_hint_min(err_def.message, "set MONGRELKV_MAX_DECODED_BYTES to at least ");
                CHECK(st_def == MK_ERR_SIZE_LIMIT && lim.decoded_exceeded && hint64 == kDec64k,
                      "64K Gemma-4-31B must fail default 4 GiB cap with exact 10737418240 hint: %s",
                      err_def.message.c_str());
                env_dec.set(std::to_string(hint64).c_str());
                CHECK(mk_fast::mkkv_parse_headers(static_cast<const uint8_t *>(mm.ptr), sz64, 0, parsed, 0u, 0u, &lim) == MK_OK &&
                          parsed.n_tokens == kTok64k,
                      "64K Gemma-4-31B must pass with exact printed MONGRELKV_MAX_DECODED_BYTES");
            } else {
                const int err_no = errno;
                CHECK(err_no == ENOMEM, "unexpected mmap failure for 64K Gemma-4-31B test (errno=%d)", err_no);
                std::fprintf(stderr, "NOTE: skipped 64K mmap test due to ENOMEM\n");
            }
        }
#endif
    }
}
